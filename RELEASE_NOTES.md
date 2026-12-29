# VOVR-Stream v0.1.0

This release adds Comfy Registry metadata for `vovr-stream` and verifies the existing VOVR-Fast streaming node in a real ComfyUI queue. Inference code and model weights are unchanged from v0.1.0-alpha.

## Highlights

- Rolling frame and conditioning buffers, persistent temporal K/V, spatial tiling and incremental MP4 encoding.
- ComfyUI video-path node, downloadable example workflow, and a reusable Python API.
- Compatible audio passthrough and preservation of video presentation timestamps.
- Pinned model downloads and SHA-256 verification.

## Compatibility

The engine accepts local fixed-resolution SDR video and writes H.264 MP4. The optional AVC/AAC-LC MP4 cursor is a preview. The default reader uses PyAV.

ComfyUI 0.41.0 completed a [CUDA queue test](review/comfyui-0.1.0.json) on six silent variable-frame-rate frames at 2× (48 × 32 → 96 × 64). The returned MP4 decoded with matching presentation timestamps and end time. The 300-frame, 4,500-frame and 37-frame 1080p runs were separate engine tests.

[Documentation](README.md) · [Models](MODELS.md) · [Validation records](REVIEW.md) · [License notices](NOTICE.md)
