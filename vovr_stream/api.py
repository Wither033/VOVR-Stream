"""Host-independent in-process entry point. Import inference libraries only on use."""
from __future__ import annotations

from contextlib import closing, nullcontext
import hashlib
import json
import logging
from pathlib import Path

MANIFEST = Path(__file__).resolve().with_name("weights.json")
LOG = logging.getLogger(__name__)


def verify_weights(directory, interrupt, report):
    """Authenticate the four pinned local files using a fixed-size read buffer."""
    files = json.loads(MANIFEST.read_text("utf-8"))["files"]
    paths = [(directory / Path(spec["path"]).name, spec) for spec in files]
    for path, spec in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing VOVR-Fast weight {path.name}. "
                                    "Place all four files from MODELS.md directly in model_dir.")
        if path.stat().st_size != spec["size"]:
            raise ValueError(f"Unexpected size for {path.name}. Check the revision in MODELS.md.")
    total = sum(spec["size"] for _, spec in paths)
    consumed = 0
    last = -1
    for path, spec in paths:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while data := stream.read(1024 * 1024):
                interrupt()
                digest.update(data)
                consumed += len(data)
                value = consumed * 50 // total
                if value != last:
                    report(value)
                    last = value
        if digest.hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}. Use the pinned download in MODELS.md.")


def _noop(*args):
    pass


def restore_video(source, destination, *, model_dir, scale=2, device="cpu",
                  ram_mib=0, vram_mib=4608, tile_size=512, overlap=128,
                  audio="auto", reader="standard", interrupt=_noop, report=_noop):
    """Restore a local file and return its path only after the final MP4 index is closed.

    interrupt() must raise to cancel. report(value) accepts integers in 0..1000.
    The caller supplies paths and may optionally provide both callbacks.
    """
    source, destination, model_dir = Path(source), Path(destination), Path(model_dir)
    if not source.is_file():
        raise FileNotFoundError("Select a local input video.")
    if scale not in (1, 2, 4) or reader not in ("standard", "mp4_cursor"):
        raise ValueError("Expected scale 1, 2 or 4 and reader standard or mp4_cursor.")
    if destination.suffix.lower() != ".mp4" or destination.exists():
        raise ValueError("A new MP4 destination is required.")
    if audio not in ("auto", "copy", "aac", "none"):
        raise ValueError("Unsupported audio mode.")
    interrupt()
    try:
        import torch
        from .engine import Stream
        from .media import Source, output_file
        from .models import Models
        from .resources import JobProgress, plan_for
        from .tiles import Grid
    except ImportError as exc:
        raise ImportError("Check the VOVR-Stream dependencies in the active Python environment. "
                          f"Import failed for {exc.name}.") from exc

    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Select CPU or a native BF16 CUDA device.")
    context = torch.cuda.device(target) if target.type == "cuda" else nullcontext()
    with context, torch.inference_mode(), Source(source, reader=reader) as src:
        grid = Grid(src.hw, scale, tile_size, overlap)
        plan = plan_for(grid, target, ram_mib, vram_mib)
        total = src.container.video.count if src.bounded else src.video.frames
        progress = JobProgress(target, total, interrupt, report)
        LOG.info("VOVR-Fast %s, reader=%s, tiles=%s, state=%s, resident blocks=%d, "
                 "estimated RAM=%d MiB, planned VRAM=%d MiB",
                 target, reader, grid.shape, plan.storage, plan.resident, plan.ram_mib, plan.vram_mib)
        verify_weights(model_dir, progress.guard, report)
        model = Models(model_dir, target, plan.resident, progress=progress.loading)
        progress.guard()
        engine = Stream(model, grid, seed=0, storage=plan.storage, tiled_encoder=plan.tiled,
                        pause=0.015 if target.type == "cuda" else 0, progress=progress)
        with output_file(destination, src, grid.hw, audio=audio) as sink:
            with closing(engine.frames(src.frames())) as frames:
                for frame in frames:
                    interrupt()
                    sink.write(frame)
            progress.guard()
        LOG.info("VOVR-Fast saved %d frames in %d windows with %d tile KV reuses. Audio %s",
                 sink.count, engine.stats.windows, engine.stats.kv_reuses, sink.result["audio"])
    report(1000)
    return destination
