# VOVR-Stream

[中文](README.md) · [Model downloads](MODELS.md) · [Workflow](examples/VOVR-Stream.json) · [Review scope](REVIEW.md)

**v0.1.0-alpha · Internal review**

**VOVR-Stream implements streaming video inference for [VOVR-Fast](https://github.com/PolyU-VCLab/VOVR).** It decodes a local file incrementally and builds visual conditions and noise only for the active window. Every spatial tile keeps its codec state and all 30 layers of K/V history across windows. Completed frames go straight to the encoder on one continuous timeline.

The contribution is end-to-end scheduling, memory control and synchronization across media I/O and inference. The model weights, windowed attention, TAE-bi and LRDec come from upstream. **ComfyUI** is the default integration. Its graph passes video paths and never needs a full-length `IMAGE` batch. Other hosts can import the independent [Python engine](vovr_stream/api.py).

## Measurements

These were **engine runs before the ComfyUI integration**. Both used the standard reader, the same CC0 source, 256×144 → 512×288 at 2×, an RTX 4060 Ti 8 GB and 32 GB of system RAM.

| Input | Peak process RSS | Peak PyTorch reserved VRAM | Temporal windows |
|---|---:|---:|---:|
| 300 frames, 10.01 s | 1,545.8 MiB | 4,076 MiB | 38 |
| 4,500 frames, 150.15 s | 1,553.0 MiB | 4,076 MiB | 563 |

Repeating the clip 15 times increased peak RSS by **7.2 MiB**. Both runs retained at most 26 reference frames. The longer run emitted 4,479 frames before input EOF and reused the previous window's K/V state 562 times. Reopening each result showed zero video PTS drift and zero timestamp drift for copied AAC packets. The compressed audio payloads and decoded PCM matched the source.

A separate 37-frame run from 960×540 to 1920×1080 used 15 tiles and 10,611.8 MiB peak RSS. Resolution and tile count matter. The figures above describe the engine process on CUDA. ComfyUI adds its own allocations, and the default CPU path has a different weight footprint.

**The node adapter has passed static and simulated-host checks only.** A real ComfyUI queue run is still pending. Image-quality improvements, 4K and unrestricted duration have not been established. See [review notes](REVIEW.md).

## Getting started with ComfyUI

1. Place this folder at `ComfyUI/custom_nodes/VOVR-Stream`. Install [the dependencies](requirements.txt) in ComfyUI's Python environment. Keep its PyTorch installation, preferably 2.5 or newer. PyAV must include libx264 and AAC support.
2. Follow [the pinned model guide](MODELS.md). Place the four safetensors files directly in `ComfyUI/models/vovr_stream/`. The node checks sizes and SHA-256 at execution. It never downloads weights automatically.
3. Copy [the sample](examples/birds.mp4) to `ComfyUI/input/birds.mp4`. Restart ComfyUI and drag [the workflow](examples/VOVR-Stream.json) onto the canvas. Alternatively, search for **VOVR-Fast • Stream Video** under `video/upscaling`.
4. Set `video_path` to a file relative to the input directory, such as `clips/source.mp4`. Choose scale and memory budgets, then queue the graph. Each successful job creates a new MP4 under `ComfyUI/output/vovr_stream/` and returns its absolute path as a `STRING`.

## Controls

| Control | Behavior |
|---|---|
| `video_path` | Local MP4, MOV, M4V, MKV, WebM or AVI inside the input directory. URLs, absolute paths and traversal are rejected. |
| `scale` | 2× by default, with 4× and same-size 1× available. |
| `device` | Defaults to the slower FP32 `cpu` route. Choose `comfy_cuda` explicitly to use ComfyUI's selected CUDA device with native BF16 support. |
| `ram_budget_mib` | Estimated working RAM for this job. Zero uses available memory with 4 GiB left for the host. The CPU route also holds the expanded model. |
| `vram_budget_mib` | CUDA planning target, default 4,608 MiB. Zero uses free VRAM up to 6,400 MiB. This guides layer placement and state storage. Both budgets are estimates, with no changes to the host allocator. |
| `tile_size` / `overlap` | Output-space pixels, default 512 / 128. Use multiples of 16 and keep overlap below tile size. Smaller tiles can increase the number of stored tile histories. |
| `audio` | `auto` copies compatible tracks and converts others to AAC. Choose `copy`, `aac` or `none` to override. Only copying retains the compressed payloads. |
| `reader` | `standard` uses PyAV. The preview `mp4_cursor` pages through non-fragmented MP4 tables with one avc1 track and at most one ordinary AAC-LC track. Select standard for other layouts. |

## Other Python hosts

Make the repository root importable, or integrate the `vovr_stream/` package with its manifest and license files. Use Python 3.11+, PyTorch and the dependencies above. The engine has no ComfyUI imports.

```python
from vovr_stream import restore_video

result = restore_video(
    "examples/birds.mp4",
    "output/birds-2x.mp4",
    model_dir="models/vovr_stream",
    scale=2,
    device="cpu",
)
```

Provide an unused MP4 destination. The function returns a `pathlib.Path` after finalization. Optional hooks are `report(value)` for progress from 0 to 1000 and `interrupt()` to raise on cancellation.

## Limits

- Use local seekable, fixed-resolution SDR files. The node writes 8-bit H.264 MP4, preserves presentation intervals and normalizes the source clock origin. Tone-map PQ / HLG first. Subtitles, chapters and attachments are omitted.
- Frame and model buffers depend on canvas dimensions, tile count and the temporal window. Standard demux can still retain an index that grows with clip length. The preview reader completed a 300-frame model run. VRAM pressure interrupted its 4,500-frame rerun.
- The temporary file and index live beside the destination. The completed file appears after the final index is written. Normal cancellation and handled errors discard the unfinished job. Resume is unavailable.
- See [NOTICE.md](NOTICE.md) and [LICENSE](LICENSE) for contributors, third-party terms and the CC0 video.
