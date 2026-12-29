# VOVR-Stream

**Streaming video restoration with VOVR-Fast.**

[中文](README.zh-CN.md) · [Models](MODELS.md) · [ComfyUI workflow](examples/VOVR-Stream.json) · [Technical notes](REVIEW.md) · [License](LICENSE)

VOVR-Stream brings continuous, file-to-file inference to [VOVR-Fast](https://github.com/PolyU-VCLab/VOVR). It processes long videos in temporal windows, retains the model's history between windows, and encodes restored frames as they become available.

The engine is reusable from Python. ComfyUI is the default integration.

![VOVR-Stream inference pipeline](docs/assets/pipeline.svg)

## Features

- **Streaming inference** — bounded frame buffers, rolling visual conditioning and continuous per-layer attention state.
- **Memory-conscious execution** — spatial tiling and configurable RAM and VRAM budgets.
- **File-to-file restoration** — 1× restoration, 2× and 4× scaling, with incremental video encoding.
- **Audio and timing** — preserve compatible compressed audio and source presentation timestamps, including variable frame rate.
- **ComfyUI integration** — one node takes an input video path and saves an MP4 without expanding the entire video into an IMAGE batch.
- **Python API** — embed the same inference engine in other applications.

## Results

| Input (256 × 144) | VOVR-Stream 2× (512 × 288) |
| :---: | :---: |
| ![Source frame](docs/assets/input-frame.png) | ![Restored frame](docs/assets/restored-frame.png) |

<sub>Actual corresponding frames from the 300-frame run. Source: [NOMO feeding](https://commons.wikimedia.org/wiki/File:NOMO_feeding.webm), auburn, CC0.</sub>

### Memory over video duration

| Source frames | Duration | Peak process RAM | Peak reserved VRAM |
| ---: | ---: | ---: | ---: |
| 300 | 10.01 s | 1,545.8 MiB | 4,076 MiB |
| 4,500 | 150.15 s | 1,553.0 MiB | 4,076 MiB |

**15× more frames, 7.2 MiB additional peak process RAM.** Both runs used the same 2× resolution, BF16 VOVR-Fast, RTX 4060 Ti 8 GB and 32 GB system RAM. The longer clip repeats the same CC0 material to control other variables. Its AAC payload and decoded audio were preserved, and all video presentation timestamps matched.

A separate 37-frame 1080p run used 15 spatial tiles and peaked at 10,611.8 MiB process RAM. Resolution and tiling affect memory requirements independently of duration. See [run records and verification scope](REVIEW.md).

> **ComfyUI 0.41.0** completed a [six-frame CUDA queue test](review/comfyui-0.1.0.json) with the four pinned weights. The node processed a silent 48 × 32 variable-frame-rate clip in two temporal windows. The returned MP4 decoded at 96 × 64. All six presentation timestamps and the end time matched. The longer runs above measured the engine separately.

## Quick start

### 1. Install in ComfyUI

Clone the repository into the custom nodes directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Wither033/VOVR-Stream.git
cd VOVR-Stream
python -m pip install -r requirements.txt
```

Use the Python environment that runs ComfyUI. For Windows Portable, run the dependency command with its bundled Python instead. The project uses ComfyUI's installed PyTorch; a BF16-capable CUDA device is recommended for GPU inference. CPU execution is available.

### 2. Download models

Download the four pinned safetensors (3.32 GB total) from the [model guide](MODELS.md), then place them in:

```text
ComfyUI/models/vovr_stream/
├── vovr_dit_g02_2k_ema.safetensors
├── tae_bi_ema.safetensors
├── lrdec_4k_ema.safetensors
└── dinov2_vitb14.safetensors
```

Existing files with the same SHA-256 can be reused.

### 3. Run a workflow

1. Copy a video into `ComfyUI/input/`. To try the example, use [birds.mp4](examples/birds.mp4).
2. Restart ComfyUI and load [VOVR-Stream.json](examples/VOVR-Stream.json), or add **VOVR-Fast • Stream Video** under `video/upscaling`.
3. Select the input-relative video path, scale, device and memory budget. Set `device` to `comfy_cuda` for CUDA inference or `cpu` for CPU.
4. Queue the workflow. The node saves the restored MP4 under `ComfyUI/output/vovr_stream/` and returns the path.

## Configuration

| Parameter | Description |
| --- | --- |
| `scale` | 1× restoration, 2× or 4× upscale |
| `device` | `cpu` or ComfyUI's CUDA device |
| `ram_budget_mib`, `vram_budget_mib` | Memory planning targets for the job |
| `tile_size`, `overlap` | Output-space tile edge and overlap; smaller tiles reduce working-set pressure |
| `audio` | Auto, copy, AAC transcoding or silent output |
| `reader` | Standard PyAV reader or preview MP4 cursor for supported AVC/AAC files |

The current engine handles local, fixed-resolution SDR video and writes H.264 MP4. More on resource planning, supported media and the optional MP4 cursor in [Technical notes](REVIEW.md).

## Python integration

The engine can be imported independently of ComfyUI from the repository or installed as a Python package. It uses the same model files and API for every host.

```python
from vovr_stream import restore_video

output = restore_video(
    "input.mp4",
    "restored.mp4",
    model_dir="models/vovr_stream",
    scale=2,
    device="cuda:0",
)
```

`restore_video` returns the completed MP4 path and accepts optional progress and cancellation callbacks. See [API implementation](vovr_stream/api.py) for the full signature.

## Acknowledgements

VOVR-Stream builds on the [VOVR project](https://github.com/PolyU-VCLab/VOVR), including its VOVR-Fast model, temporal attention, TAE-bi and LRDec. Visual conditioning uses [DINOv2](https://github.com/facebookresearch/dinov2). Model conversions are sourced from the [VOVR-Fast-ComfyUI repository](https://huggingface.co/suigintoudesu/VOVR-Fast-ComfyUI). The original model and papers deserve attribution to their authors.

New integration code is MIT-licensed; inherited components retain their original licenses. See [LICENSE](LICENSE) and [NOTICE](NOTICE.md) for details.
