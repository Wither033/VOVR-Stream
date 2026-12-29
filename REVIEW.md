# Technical notes

[VOVR-Stream](README.md) · [中文说明](README.zh-CN.md) · [Model files](MODELS.md)

## Inference design

VOVR-Stream keeps media decoding, temporal inference and output encoding on the same timeline.

| Stage | Implementation |
| --- | --- |
| Video decoding | [media.py](vovr_stream/media.py), [reader.py](vovr_stream/reader.py) |
| Temporal windows | [windows.py](vovr_stream/windows.py), [engine.py](vovr_stream/engine.py) |
| Models and visual conditioning | [models.py](vovr_stream/models.py), [upstream](vovr_stream/upstream/) |
| Spatial tiles and blending | [tiles.py](vovr_stream/tiles.py) |
| Memory planning | [resources.py](vovr_stream/resources.py) |
| Incremental MP4 output | [mp4.py](vovr_stream/mp4.py) |
| In-process API and ComfyUI integration | [api.py](vovr_stream/api.py), [nodes.py](nodes.py) |

TAE-bi uses up to 12 frames of encoder lookahead. The DiT processes two latent frames per window and retains up to two previous latent frames of per-layer attention history. Absolute RoPE positions are calculated for the active window instead of wrapping at the upstream table length. Visual conditions follow the upstream frame-group schedule; overlapping spatial tiles share consistent noise and are blended at the latent and decoded output boundaries.

The audio cursor follows the original media timestamps. Compatible AAC packets can be copied instead of re-encoded. MP4 indices are constructed with disk-backed sample tables after the media packets have been written.

## Measured engine runs

Raw counts and media checks are available in [engine-runs.json](review/engine-runs.json). Measurements use the underlying engine before the ComfyUI adapter was extracted, on Windows with Python 3.13.11, PyTorch 2.13.0+cu130, PyAV 19.0.1, RTX 4060 Ti 8 GB, and 32 GB system RAM.

### Duration scaling

Both runs use the same 256 × 144 source geometry and 512 × 288 output geometry, BF16 weights, standard PyAV reading, GPU K/V storage, H.264 encoding and AAC passthrough.

| Metric | 300 frames | 4,500 frames |
| --- | ---: | ---: |
| Peak process RSS | 1,545.8 MiB | 1,553.0 MiB |
| Peak PyTorch reserved VRAM | 4,076 MiB | 4,076 MiB |
| Temporal windows | 38 | 563 |
| Peak reference queue | 26 frames | 26 frames |

The 4,500-frame input is a 15× repeat of the same sample. Output began after 25 input frames; 4,479 output frames were emitted before input EOF. The long run preserved all 4,500 video timestamp positions, 7,040 AAC packet timestamps and payloads, and 7,207,200 decoded audio samples per channel. Peak RSS includes model loading.

### Spatial resolution

A separate 37-frame 960 × 540 → 1920 × 1080 run used 15 overlapping spatial tiles with temporal state on CPU. Peak process RSS was 10,611.8 MiB; peak PyTorch reserved VRAM was 4,002 MiB. Its video and AAC timestamps and decoded audio were verified. An early CPU-only run completed six small, silent output frames.

## Media and resource settings

The standard reader supports common local fixed-resolution SDR video, with H.264 MP4 output. In the initial preview, the optional MP4 cursor is restricted to compatible non-fragmented AVC video with at most one ordinary AAC-LC track. The cursor completed real 300-frame inference (1,541.9 MiB peak RSS); its 4,500-frame media traversal was checked independently, while full inference was interrupted by GPU resource pressure. The conventional reader may allocate container indices that grow with duration.

RAM and VRAM settings are scheduling estimates rather than system-enforced caps. Larger frames, more tiles, model loading and other host workloads affect the actual peak. Different execution devices, precision and batching can produce numerical differences. On identical weights, noise and calculation order, an earlier four-case comparison matched 8-bit pixels exactly; an independent parallel BF16 schedule differed, while its FP32 comparison stayed within 1/255.

## Integration status

ComfyUI 0.41.0 ran `VOVRStreamUpscale` through its local queue API on Windows with an RTX 4060 Ti 8 GB. The prompt used the [example workflow](examples/VOVR-Stream.json) with a silent six-frame clip, `comfy_cuda` and a 4,096 MiB VRAM planning budget. The node verified all four pinned weight hashes and reused the first window’s attention cache in the second window. The host reported zero cached nodes. ComfyUI recorded `success` and returned a path under `output/vovr_stream/`.

Independent decoding confirmed six H.264 frames at 96 × 64 from 48 × 32 input. The variable presentation timestamps and video end time matched exactly. The [queue and media record](review/comfyui-0.1.0.json) identifies the tested source commit, prompt, relative output path and file hashes. Version 0.1.0 keeps the same node and inference code.

Earlier checks covered package import, source syntax, five simulated host and file-dispatch tests, and the [ComfyUI workflow 1.0 schema](https://docs.comfy.org/specs/workflow_json). The short queue test did not cover frontend interaction, audio, long videos, live cancellation or memory sharing with other models. The engine runs above were measured separately. Experimental cache compaction, dynamic layer migration and delayed CPU weight expansion remain excluded.

[Release notes](RELEASE_NOTES.md) · [Model provenance and licenses](NOTICE.md)
