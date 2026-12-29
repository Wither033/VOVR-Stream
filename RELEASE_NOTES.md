# VOVR-Stream v0.1.0-alpha

The initial preview of VOVR-Stream introduces continuous file-to-file VOVR-Fast inference and a ComfyUI integration.

## Highlights

- Rolling frame and conditioning buffers, persistent temporal K/V, spatial tiling and incremental MP4 encoding.
- ComfyUI video-path node, downloadable example workflow, and a reusable Python API.
- Compatible audio passthrough and preservation of video presentation timestamps.
- Pinned model downloads and SHA-256 verification.

## Compatibility

Local fixed-resolution SDR input; H.264 MP4 output. The optional AVC/AAC-LC MP4 cursor is a preview. The default reader uses PyAV.

The underlying engine has completed real 300-frame, 4,500-frame and short 1080p runs. The ComfyUI interface has passed contract and workflow schema checks, with in-host model execution pending.

[Documentation](README.md) · [Models](MODELS.md) · [Validation records](REVIEW.md) · [License notices](NOTICE.md)
