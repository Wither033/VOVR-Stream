"""Strict, local-only loading for the release weights. No hub, pickle or ComfyUI import."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from .upstream.dit import WanVSRModel
from .upstream.lora import inject_lora_into_wanmodel
from .upstream.lrdec import LRCondDecoder
from .upstream.tae import TAEBi, lookahead

CFG = json.loads((Path(__file__).parent / "upstream" / "release.json").read_text("utf-8"))
CHECKPOINTS = ("tae_bi_ema.safetensors", "lrdec_4k_ema.safetensors",
               "dinov2_vitb14.safetensors", "vovr_dit_g02_2k_ema.safetensors")


def _strict(module, path):
    module.load_state_dict(load_file(str(path), device="cpu"), strict=True, assign=True)
    return module.eval().requires_grad_(False)


def codecs(root, device):
    with torch.device("meta"):
        encoder = TAEBi(enc_lookahead="stage2", dec_lookahead="stage2", super_decoder=True)
        decoder = LRCondDecoder(dec_lookahead="stage2")
    encoder = _strict(encoder, root / CHECKPOINTS[0])
    decoder = _strict(decoder, root / CHECKPOINTS[1])
    future = lookahead(encoder)
    # StreamingTAEBi creates an unused decoder state too. No decoder weights
    # from the encoder checkpoint need to be resident for LRDec inference.
    encoder.decoder = torch.nn.Sequential()
    return encoder.to(device), decoder.to(device), future


class DinoCondition:
    """ViT-B/14 through block 8 inclusive, without the final LayerNorm.

    Uses the public facebook/dinov2-base tensor names. Each crop gets its own
    32x32 patch grid, including small non-square edge tiles.
    """
    def __init__(self, path, device):
        self.device = torch.device(device)
        self.depth = CFG["dino_layer"] + 1
        self.grid = 16 * (CFG["resolution"] // 256)
        self.params = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("encoder.layer.") and int(key.split(".")[2]) >= self.depth:
                    continue
                if key.startswith(("layernorm.", "embeddings.mask_token")):
                    continue
                self.params[key] = f.get_tensor(key).to(device=self.device, dtype=torch.float32)
        def const(rgb):
            return torch.tensor(rgb, device=device).view(1, 3, 1, 1)
        self.mean = const((0.485, 0.456, 0.406))
        self.std = const((0.229, 0.224, 0.225))
        # Meta's ViT packs Q/K/V into one linear op. Match both the GEMM
        # shape and the CPU positional resampling used before moving to CUDA.
        for i in range(self.depth):
            prefix = f"encoder.layer.{i}.attention.attention."
            for suffix in (".weight", ".bias"):
                self.params[prefix + "qkv" + suffix] = torch.cat([
                    self.params.pop(prefix + name + suffix) for name in ("query", "key", "value")
                ], 0)
        pos = self.params.pop("embeddings.position_embeddings").cpu()
        grid = pos[:, 1:].transpose(1, 2).reshape(1, 768, 37, 37)
        grid = F.interpolate(grid, (self.grid, self.grid), mode="bicubic",
                             align_corners=False, antialias=True)
        self.position = torch.cat((pos[:, :1], grid.flatten(2).transpose(1, 2)), 1).to(device)

    def __call__(self, tile):
        p = self.params
        x = ((tile.float() * 0.5 + 0.5) - self.mean) / self.std
        x = F.interpolate(x, (14 * self.grid,) * 2, mode="bicubic", align_corners=False)
        proj = "embeddings.patch_embeddings.projection."
        x = F.conv2d(x, p[proj + "weight"], p[proj + "bias"], stride=14)
        x = x.flatten(2).transpose(1, 2)
        cls = p["embeddings.cls_token"].expand(x.size(0), 1, -1)
        x = torch.cat((cls, x), 1) + self.position
        batch, tokens = x.shape[:2]
        for i in range(self.depth):
            prefix = f"encoder.layer.{i}."

            def linear(z, part):
                key = prefix + part
                return F.linear(z, p[key + ".weight"], p[key + ".bias"])

            def norm(z, name):
                key = prefix + name
                return F.layer_norm(z, (768,), p[key + ".weight"], p[key + ".bias"], 1e-6)

            y = norm(x, "norm1")
            packed = linear(y, "attention.attention.qkv").reshape(batch, tokens, 3, 12, 64)
            q, k, v = (t.transpose(1, 2) for t in packed.unbind(2))
            y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, tokens, 768)
            x = x + linear(y, "attention.output.dense") * p[prefix + "layer_scale1.lambda1"]
            y = linear(F.gelu(linear(norm(x, "norm2"), "mlp.fc1")), "mlp.fc2")
            x = x + y * p[prefix + "layer_scale2.lambda1"]
        return x[:, 1:].contiguous()


def load_dit(path, device, resident, progress=None):
    with torch.device("meta"):
        m = WanVSRModel(dim=CFG["dim"], ffn_dim=CFG["ffn_dim"], freq_dim=CFG["freq_dim"],
                        num_heads=CFG["num_heads"], num_layers=CFG["depth"],
                        chunk_attn_sizes=CFG["chunk_attn_sizes"])
        inject_lora_into_wanmodel(m, rank=CFG["lora_rank"])
    # A single safetensors mapping held by even one FP32 bias retains the
    # working set of the entire DiT during conversion. Open one group at a
    # time and copy directly into its final placement. The meta module never
    # owns a second set of initialized parameters.
    expected = m.state_dict()
    groups = [[] for _ in range(len(m.blocks) + 1)]
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if keys != set(expected):
            missing, extra = set(expected) - keys, keys - set(expected)
            raise ValueError(f"Incompatible release DiT. Missing {len(missing)}, extra {len(extra)} tensors.")
        for key in sorted(keys):
            if tuple(f.get_slice(key).get_shape()) != expected[key].shape:
                raise ValueError(f"Incompatible tensor shape: {key}")
            group = int(key.split(".")[1]) + 1 if key.startswith("blocks.") else 0
            groups[group].append(key)
    host_only = torch.device(device).type == "cpu"
    weights = {}
    for index, names in enumerate(groups):
        if progress is not None:
            progress("DiT", index, len(groups) - 1)
        dest = device if host_only or index <= resident else "cpu"
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in names:
                src = f.get_tensor(key)
                if src.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(f"Expected the BF16 release DiT, got {src.dtype} at {key}")
                dtype = torch.float32 if host_only else src.dtype
                weights[key] = src.to(device=dest, dtype=dtype, copy=True)
                del src
    m.load_state_dict(weights, strict=True, assign=True)
    m.resident_blocks = len(m.blocks) if host_only else resident
    return m.eval().requires_grad_(False)


class Models:
    """Weights are shared by all tiles. Their recurrent states live in Stream."""
    @torch.no_grad()
    def __init__(self, root, device, resident=30, progress=None):
        root = Path(root)
        self.device = torch.device(device)
        for name in CHECKPOINTS:
            if not (root / name).is_file():
                raise FileNotFoundError(f"Missing {root / name}. Install the pinned weights listed in weights.json")
        if progress is not None:
            progress("TAE-bi and LRDec")
        self.encoder, self.decoder, self.future = codecs(root, self.device)
        if progress is not None:
            progress("DINOv2")
        self.dino = DinoCondition(root / CHECKPOINTS[2], self.device)
        self.dit = load_dit(root / CHECKPOINTS[3], self.device, resident, progress)
        self.mean, self.std = (torch.tensor(CFG[k]).reshape(1, 16, 1, 1, 1)
                               for k in ("latents_mean", "latents_std"))
        self.t = torch.full((1,), CFG["gan_t"], device=self.device)

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def denoise(self, lq, noise, context, kv, index):
        inp = torch.cat((lq, noise), 1)
        with self.autocast():
            velocity = self.dit(inp, self.t, context, kv_cache=kv, frame_offset=index,
                                write_kv_cache=True)
        return noise - CFG["gan_t"] * velocity
