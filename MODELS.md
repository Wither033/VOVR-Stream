# VOVR-Fast · 模型文件 / Model files

从下表下载 4 个 safetensors。合计 3,317,845,420 字节，约 3.32 GB。下载链接固定在[同一个修订](https://huggingface.co/suigintoudesu/VOVR-Fast-ComfyUI/tree/12b7adf52243f209a98a4521a130ddbdb971bc1d)。已有相同校验值的文件可直接复用。

ComfyUI 默认读取 `ComfyUI/models/vovr_stream/`。请把四个文件直接放在这个目录，保留文件名，无需复制远端子目录。其他 Python 宿主用 `model_dir` 指向同样的目录结构。

Download the four safetensors below, approximately 3.32 GB total. Place them together under `ComfyUI/models/vovr_stream/`, without the remote subfolders. Other hosts can pass the same directory as `model_dir`. Existing files with matching digests can be reused.

| 组件 / Component | 固定下载 / Pinned download | Bytes |
|---|---|---:|
| TAE-bi | [tae_bi_ema.safetensors](https://huggingface.co/suigintoudesu/VOVR-Fast-ComfyUI/resolve/12b7adf52243f209a98a4521a130ddbdb971bc1d/vae/tae_bi_ema.safetensors) | 83,086,148 |
| LRDec | [lrdec_4k_ema.safetensors](https://huggingface.co/suigintoudesu/VOVR-Fast-ComfyUI/resolve/12b7adf52243f209a98a4521a130ddbdb971bc1d/vae/lrdec_4k_ema.safetensors) | 110,399,424 |
| DINOv2-B/14 | [dinov2_vitb14.safetensors](https://huggingface.co/suigintoudesu/VOVR-Fast-ComfyUI/resolve/12b7adf52243f209a98a4521a130ddbdb971bc1d/clip_vision/dinov2_vitb14.safetensors) | 173,184,888 |
| VOVR-Fast DiT · BF16, unmerged LoRA | [vovr_dit_g02_2k_ema.safetensors](https://huggingface.co/suigintoudesu/VOVR-Fast-ComfyUI/resolve/12b7adf52243f209a98a4521a130ddbdb971bc1d/slmonker_dropin/bf16/vovr_dit_g02_2k_ema.safetensors) | 2,951,174,960 |

## SHA-256

```text
5df151b617a31ea0ef53bacd62cae33e1e0909c93ce31df6e1b62c0b86494789  tae_bi_ema.safetensors
086363ebaa3892115459c7dd93efba074a0372d27cc65adde1910b5facffacdd  lrdec_4k_ema.safetensors
6b46ecb36dc43c662722a2366122d2749642e0acfb6742b04fea6754e2a08bde  dinov2_vitb14.safetensors
f6f11a97a4c94204eaa03335b3c40e0e7a8952c3ca5672f3e06e9d44f74856a2  vovr_dit_g02_2k_ema.safetensors
```

每次开始推理前，核心按[本地清单](vovr_stream/weights.json)核对文件大小和 SHA-256。缺失或不符时停止。模型不随仓库分发，加载过程不请求网络或执行远端代码。请勿混用已合并 LoRA、其他量化或不同架构的权重。

The engine checks file sizes and SHA-256 against the [local manifest](vovr_stream/weights.json) before inference. Missing or mismatched files stop the job. No model is bundled, fetched automatically or loaded as remote code. Merged-LoRA and other quantized variants are incompatible with this preset.

[来源与许可 / Sources and licenses](NOTICE.md)
