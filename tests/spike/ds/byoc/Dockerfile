# Spike C's own image (docs/research/2026-10-12-deployment-spec.md section 9 row C): python:3.13-slim (from public
# ECR's Docker official-images mirror, so no Docker Hub limits) plus a stdlib server on 8080. The non-root variant
# builds with --build-arg RUN_AS=1000 --build-arg PORT_HINT=7860, the shape of a Hugging Face Docker Space image.
FROM public.ecr.aws/docker/library/python:3.13-slim
ARG RUN_AS=0
ARG PORT_HINT=8080
COPY server.py /opt/byoc/server.py
EXPOSE ${PORT_HINT}
USER ${RUN_AS}
ENTRYPOINT ["python", "/opt/byoc/server.py"]
