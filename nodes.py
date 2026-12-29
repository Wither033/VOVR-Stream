"""A terminal ComfyUI node that passes file paths, never an IMAGE batch."""
from __future__ import annotations

from pathlib import Path, PureWindowsPath
from uuid import uuid4

import folder_paths

from .vovr_stream import restore_video


def input_file(value: str) -> Path:
    root = Path(folder_paths.get_input_directory()).resolve()
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Enter a video path relative to ComfyUI's input directory.")
    relative = Path(value.strip().replace("\\", "/"))
    if (relative.is_absolute() or PureWindowsPath(value).drive or ":" in value
            or ".." in relative.parts or "\x00" in value):
        raise ValueError("Use an input-relative video path without a drive, URL or parent traversal.")
    source = (root / relative).resolve()
    if not source.is_relative_to(root):
        raise ValueError("The input must stay inside ComfyUI's input directory.")
    if source.suffix.lower() not in {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}:
        raise ValueError("Expected a local MP4, MOV, M4V, MKV, WebM or AVI file.")
    if not source.is_file():
        raise FileNotFoundError(f"Video missing under ComfyUI input: {relative}")
    return source


class VOVRStreamUpscale:
    CATEGORY = "video/upscaling"
    FUNCTION = "upscale"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    DESCRIPTION = ("Run VOVR-Fast on a local SDR file. Save a new MP4 under output/vovr_stream "
                   "and return its absolute path. The CPU default never requests CUDA.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video_path": ("STRING", {"default": "birds.mp4", "multiline": False,
                                      "tooltip": "Relative to ComfyUI/input, e.g. clips/birds.mp4."}),
            "scale": (["2x", "4x", "1x"],),
            "device": (["cpu", "comfy_cuda"], {"tooltip": "Use CPU or ComfyUI's selected BF16 CUDA GPU."}),
            "ram_budget_mib": ("INT", {"default": 0, "min": 0, "max": 1048576, "step": 256,
                                       "tooltip": "Estimated job RAM. 0 uses available RAM minus headroom."}),
            "vram_budget_mib": ("INT", {"default": 4608, "min": 0, "max": 131072, "step": 128,
                                        "tooltip": "Planning target for CUDA only. 0 uses available VRAM."}),
            "tile_size": ("INT", {"default": 512, "min": 64, "max": 512, "step": 16,
                                  "tooltip": "Tile edge in output pixels."}),
            "overlap": ("INT", {"default": 128, "min": 0, "max": 496, "step": 16,
                                "tooltip": "Must be smaller than tile_size."}),
            "audio": (["auto", "copy", "aac", "none"],),
            "reader": (["standard", "mp4_cursor"], {"tooltip": "mp4_cursor is a preview for avc1/AAC-LC MP4."}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Each explicitly queued save needs a new path, including after an
        # external application replaces or deletes a previously returned file.
        return float("nan")

    def upscale(self, video_path, scale, device, ram_budget_mib, vram_budget_mib,
                tile_size, overlap, audio, reader):
        from comfy import model_management
        from comfy.utils import ProgressBar

        source = input_file(video_path)
        if scale not in ("1x", "2x", "4x") or device not in ("cpu", "comfy_cuda"):
            raise ValueError("Unsupported scale or device selection.")
        if tile_size % 16 or overlap % 16 or not 0 <= overlap < tile_size:
            raise ValueError("Use 16-pixel increments and overlap smaller than tile_size.")
        check = model_management.throw_exception_if_processing_interrupted
        check()
        selected = "cpu"
        if device == "comfy_cuda":
            selected = str(model_management.get_torch_device())
            if selected.split(":")[0] != "cuda":
                raise ValueError("ComfyUI has no CUDA device selected. Choose cpu.")
        root = Path(folder_paths.get_output_directory()).resolve()
        subdir = (root / "vovr_stream").resolve()
        if not subdir.is_relative_to(root):
            raise ValueError("The output subdirectory must stay under ComfyUI output.")
        destination = subdir / f"vovr_{scale}_{uuid4().hex[:12]}.mp4"
        progress = ProgressBar(1000)
        result = restore_video(
            source, destination, model_dir=Path(folder_paths.models_dir) / "vovr_stream",
            scale=int(scale[0]), device=selected, ram_mib=ram_budget_mib, vram_mib=vram_budget_mib,
            tile_size=tile_size, overlap=overlap, audio=audio, reader=reader,
            interrupt=check, report=progress.update_absolute,
        )
        return {"ui": {"text": [str(result)]}, "result": (str(result),)}
