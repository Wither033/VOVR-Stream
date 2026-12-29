# VOVR-Stream · Attribution and licenses

The original VOVR-Stream scheduler, media I/O, host integration, documentation and tests are provided under the [MIT license](LICENSE). The bundled inference layers retain their upstream licenses, copyright notices and modification headers.

## Source

[PolyU-VCLab/VOVR](https://github.com/PolyU-VCLab/VOVR/tree/cd6650b4e45051c2e2733564cc3abd143dc7400f) is the model and inference reference. Copyright © 2026 VOVR Authors. Preserve its [MIT license](vovr_stream/upstream/LICENSE), [third-party notices](vovr_stream/upstream/THIRD_PARTY_NOTICES.md), [Apache 2.0 text](vovr_stream/upstream/licenses/Apache-2.0.txt) and [TAEHV MIT text](vovr_stream/upstream/licenses/TAEHV-MIT.txt).

| Included file under `vovr_stream/upstream/` | Upstream file | Changes |
|---|---|---|
| `dit.py` | `models/wan_vsr_dit.py` | Inference subset, direct window lookup, on-demand RoPE, PyTorch SDPA, direct or host-stored K/V, optional layer staging. No training or compilation framework. |
| `lora.py` | `lora_utils.py` | Inference layers and injection only. |
| `tae.py` | `tae_bi/tae_bi.py` | TAE-bi and streaming codec states. Removed training loaders and clip-level wrapper. |
| `lrdec.py` | `tae_bi/tae_bi_lr.py` | Retained low-resolution conditioning and the streaming decoder. Adapted imports and removed pickle loading. |
| `release.json` | VOVR-Fast release configuration | Inference parameters only. |

The Wan-derived transformer includes work by the Alibaba Wan Team under Apache 2.0. TAEHV-derived portions are copyright © 2025 Ollin Boer Bohan under MIT. FastVR-derived portions retain Apache 2.0. The upstream notice also describes optional components absent here, including UniMatch. The runtime uses PyTorch operations for conditioning, aligned to [DINOv2](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) and [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base), licensed under Apache 2.0.

The existing model, window-causal attention, temporal codecs, spatial blending and precision-converted weights are upstream contributions. The reference for the original whole-clip runner is [test_vsr_dit.py](https://github.com/PolyU-VCLab/VOVR/blob/cd6650b4e45051c2e2733564cc3abd143dc7400f/test_vsr_dit.py). [ComfyUI PR #18678](https://github.com/Comfy-Org/ComfyUI/pull/18678) is related work. This repository does not vendor ComfyUI.

## Weights and dependencies

The [pinned safetensors conversion](https://huggingface.co/suigintoudesu/VOVR-Fast-ComfyUI/tree/12b7adf52243f209a98a4521a130ddbdb971bc1d) corresponds to [VOVR](https://huggingface.co/VCLab-PolyU/VOVR) and DINOv2-B. VOVR-authored weights follow the upstream MIT grant. Third-party weights and installed libraries, including DINOv2, PyTorch, PyAV and the media codecs, retain their own terms. No weights, Python runtime or codec binaries are distributed in the repository.

## Sample video

[**NOMO feeding** by auburn](https://commons.wikimedia.org/wiki/File:NOMO_feeding.webm) is dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The included `examples/birds.mp4` is a scaled and transcoded excerpt. The long-run input repeated the same clip fifteen times. The short input video and two corresponding example frames are included. The restored frame is extracted from VOVR-Stream output.

| File | SHA-256 |
|---|---|
| Original WebM | `e7a3996b4c3b7d83f00854851d6c82013ac5ee51a97d22afba25459181ec2f83` |
| Included MP4 | `504f8436e0a6ec7f8c92b4262fd2464b3b0011ba498a9347f7b641e250ba9b76` |
