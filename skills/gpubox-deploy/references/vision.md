# Vision: write and speed up the app

For image classification, object detection, image segmentation and image features (embeddings) on a Ray app. The
rest of the rail is in [Write and speed up the app](write-the-app.md).

One test sorts every step. It is same outputs only if, on every example,
the labels, spans and text are identical and the scores match to float rounding. Boxes, masks and vectors
must match too.

Sources marked ml-review or wiki are gpubox's maintainers' notes, not installed with this skill: you don't need
them.

## What usually costs time in the default path
- Classification, detection and segmentation run the Hub library's pipeline on every call. The image processor
  resizes and normalizes in Python, then one forward, then the post-processing. Image features already call the backbone directly
  (`gpubox_serve/stub_image_features.py`): start that task at step 3.
- Detection and segmentation post-process in Python: boxes over the threshold, and masks scaled back to the image and
  encoded as PNG, up to the route's `max_masks`.
- Serve's batches reach `predict_batch` only for image classification. Detection, segmentation and image features answer
  one image per call.
- float32 weights on a CPU copy, the checkpoint's own dtype on the GPU.

## Try, in order
### Same outputs
1. Call the model directly under `torch.inference_mode()`. Use `call.image()`, the model's own image processor once,
   the tensors on the model's device in its dtype (`tensors_for`), one forward, and the default's post-processing.
2. Image classification: Serve's batches through `predict_batch`, to write-the-app.md's contract. After the
   processor, the images share the model's input size, so they stack into one forward.
3. For a transformer backbone, write-the-app.md's attention note: `sdpa` only if the model reports `eager`.
   For a convolutional backbone, try the channels-last memory format, and measure it.
4. Warm up in `load()` with one image at the processor's size.
5. `torch.compile` where the processor fixes the input size. Then it compiles once, in `load()`. A new shape
   recompiles mid-request. On a CPU copy, read write-the-app.md's compile note first.

### Changes outputs: the human decides
6. Half precision on the GPU, by write-the-app.md's rule.
7. A smaller input size than the model's processor uses, or another resize.
8. An exported runtime needs a package the Ray image lacks (its package list has no ONNX Runtime). gpubox vendors
   it at plan when it has a Linux wheel, and every copy start downloads it too. Propose it only with that cost stated.

## Keep
- The default's load rule per task.
  - Classification, detection and segmentation: `checked_pipeline`, so a head the weights lack fails the load.
  - Image features: the backbone (`AutoModel`). The load refuses it if the weights lack any of its layers. When
    they lack only the pooler, it serves the mean of the last hidden states as the vector. A rewrite on
    `checked_load("AutoModel", ...)` would refuse those models.
- The thresholds as the caller sends them (bounded to 0 to 1), `subtask`, `top_k` and `function_to_apply`,
  `max_masks`, masks as PNG, and the labels from the config.
- Image features: the model's own pooled output where the weights hold the pooler, else the mean of its last hidden
  states, not L2-normalised. Another pooling is another vector, which breaks every index built from the old ones.
- Images only as the runtime decoded them (`call.image()`), never a path or a URL. One model thread. `predict_batch`'s
  contract.

## Check quality
- After a same-outputs step: the same top labels, boxes and masks, and scores equal to float rounding. Image
  features' vectors must have a cosine similarity to the old ones of 1 to float rounding, after L2-normalising
  both.
- For a step that goes to the human, show them, per example: the labels before and after. Each box's overlap with
  the old one (intersection over union), the masks' overlap, the vectors' cosine similarity, and the largest score
  difference.
- One image alone and inside a batch: the same labels, scores equal to float rounding.

## Sources
- ml-review wiki: ml-libraries/huggingface, ml-libraries/pytorch, ml-libraries/ray/serve,
  ml-libraries/triton-inference-server, ml-architectures/vision, ml-architectures/embeddings.
- gpubox: `app/gpubox_serve/stub_pipeline.py`, `stub_image_features.py` and `stubs.py`.
