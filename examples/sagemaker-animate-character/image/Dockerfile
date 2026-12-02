# An own image for Wan-Animate-2 on one ml.p4d.24xlarge, built because gpubox's Ray app image cannot run this model:
# the model's attention has no SDPA fallback, so it needs flash_attn, and flash_attn publishes no wheel for the Ray
# image's torch 2.10 / Python 3.13. Here Python 3.12 and torch 2.7.1+cu126 match a published wheel, so nothing builds
# from source. No CUDA base image: the torch wheels carry the CUDA runtime, and the instance's AMI brings the driver.
FROM public.ecr.aws/docker/library/python:3.12-slim

# ffmpeg for the driving video and the written mp4, git to fetch the model's own code at a pinned commit, and gcc
# because the model's second attention path is `flex_attention`, which torch compiles at the first call: without a C
# compiler in the image every generation fails with "Failed to find C compiler", measured on a p4d on 2026-12-02.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git libgl1 libglib2.0-0 gcc g++ \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu126

# Which of the two flash-attn wheels fits is a property of the torch wheel, so ask torch instead of guessing.
ARG FLASH=2.8.3.post2
RUN abi=$(python -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')") \
    && pip install --no-cache-dir \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH}/flash_attn-${FLASH}+cu12torch2.7cxx11abi${abi}-cp312-cp312-linux_x86_64.whl"

# The model's own inference code. Its requirements.txt pins torch to a +cu126 build that this index does not serve, and
# gradio, wandb and the OSS clients are for its demo, not for us: install the subset the pipeline imports.
ARG WAN_SHA=3ad2fef7d61d6200c9c653e0fe47be7616b323f3
RUN git clone --filter=blob:none https://github.com/Wan-Video/Wan-Animate-2.git /opt/wan \
    && git -C /opt/wan checkout --quiet "${WAN_SHA}" \
    && rm -rf /opt/wan/.git
RUN pip install --no-cache-dir \
    accelerate==1.13.0 addict==2.4.0 av==12.0.0 decord==0.6.0 diffusers==0.36.0 easydict==1.13 einops==0.8.1 \
    ftfy==6.3.1 imageio==2.37.2 imageio-ffmpeg==0.6.0 kornia==0.8.3 loguru==0.7.3 moviepy==2.2.1 numpy==2.4.6 \
    omegaconf==2.3.0 opencv-python-headless==4.13.0.90 peft==0.19.1 safetensors==0.7.0 scipy==1.17.0 \
    torchsde==0.2.6 tokenizers==0.22.2 transformers==4.57.6 tqdm pillow PyYAML ninja==1.13.0

# The driving video and the reference images travel in the image: SageMaker caps a request at 6 MB and the container
# runs without egress, so neither can arrive at call time.
COPY assets /opt/animate/assets
COPY server.py /opt/animate/server.py

# gpubox reads this to pick the instance's GPU AMI. The torch wheels above are built for CUDA 12.6, so say so and
# gpubox needs no gpu_ami key in gpubox.toml.
ENV NVIDIA_REQUIRE_CUDA="cuda>=12.6"
ENV PYTHONPATH=/opt/wan PYTHONUNBUFFERED=1 WAN_ROOT=/opt/wan ASSETS=/opt/animate/assets
# Where torch writes what it compiles. /opt/ml/model is read-only, and the default sits under a home directory that
# SageMaker does not promise is writable.
ENV TORCHINDUCTOR_CACHE_DIR=/tmp/inductor TRITON_CACHE_DIR=/tmp/triton
EXPOSE 8080
ENTRYPOINT ["python", "/opt/animate/server.py"]
