# VOVR-Stream

**基于 VOVR-Fast 的长视频流式修复与超分实现。**

[English](README.md) · [模型文件](MODELS.md) · [ComfyUI 工作流](examples/VOVR-Stream.json) · [技术说明](REVIEW.md) · [许可证](LICENSE)

VOVR-Stream 将 [VOVR-Fast](https://github.com/PolyU-VCLab/VOVR) 接入连续的文件到文件推理流程。视频逐窗解码并送入模型，跨窗保留时序状态，恢复后的画面持续写入输出文件。

底层为可复用的 Python 推理引擎，ComfyUI 是默认集成方式。

![VOVR-Stream 流式推理架构](docs/assets/pipeline.svg)

## 主要特性

- **连续流式推理**：有限帧缓冲、滚动视觉条件、跨窗口保留各层注意力缓存。
- **资源控制**：空间分块与可配置的主机内存、显存预算。
- **视频修复及超分**：支持 1× 同尺寸修复、2× 和 4× 放大，增量编码输出。
- **原始音频与时间轴**：兼容音轨直接复用压缩数据，保留视频 PTS 及变帧率。
- **ComfyUI 集成**：一个节点完成视频输入与 MP4 输出，不需要展开整片 IMAGE 张量。
- **Python API**：同一推理引擎可由其他应用直接调用。

## 实际效果

| 输入（256 × 144） | VOVR-Stream 2×（512 × 288） |
| :---: | :---: |
| ![原视频帧](docs/assets/input-frame.png) | ![实际恢复帧](docs/assets/restored-frame.png) |

<sub>300 帧实测成片的对应画面。素材：[NOMO feeding](https://commons.wikimedia.org/wiki/File:NOMO_feeding.webm)，auburn，CC0。</sub>

### 长视频内存

| 输入帧数 | 时长 | 峰值进程 RAM | PyTorch 峰值预留显存 |
| ---: | ---: | ---: | ---: |
| 300 | 10.01 秒 | 1,545.8 MiB | 4,076 MiB |
| 4,500 | 150.15 秒 | 1,553.0 MiB | 4,076 MiB |

**帧数增加至 15 倍，峰值进程内存只增加 7.2 MiB。** 两次实验采用相同输入及输出分辨率、BF16 VOVR-Fast、RTX 4060 Ti 8 GB 与 32 GB 内存；长片由同一段 CC0 素材重复构成。长片音频 AAC 数据包及解码采样保持一致，视频时间戳完全匹配。

另一次 37 帧 1080p 真实输出使用 15 个空间块，峰值进程内存为 10,611.8 MiB。空间分辨率与分块数量也会影响内存。[详细实测记录](REVIEW.md)。

> **ComfyUI 0.41.0** 已在 CUDA 上使用四份指定权重完成[真实节点排队测试](review/comfyui-0.1.0.json)。节点分两个时间窗口处理了 48 × 32 的 6 帧无声变帧率视频。返回的 96 × 64 MP4 可正常解码，逐帧时间戳和结束时间均一致。上表为独立引擎实测数据。

## 快速开始

### 1. 安装 ComfyUI 节点

在 `ComfyUI/custom_nodes` 目录中克隆：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Wither033/VOVR-Stream.git
cd VOVR-Stream
python -m pip install -r requirements.txt
```

请在 ComfyUI 自身的 Python 环境安装依赖。Windows 便携版使用其内置 Python。GPU 路径推荐支持 BF16 的 CUDA 显卡，现有 PyTorch 无需由此项目更换，也可选择 CPU。

### 2. 下载模型

按[模型指南](MODELS.md)下载四个固定修订的 safetensors（合计约 3.32 GB）：

```text
ComfyUI/models/vovr_stream/
├── vovr_dit_g02_2k_ema.safetensors
├── tae_bi_ema.safetensors
├── lrdec_4k_ema.safetensors
└── dinov2_vitb14.safetensors
```

已有 SHA-256 一致的权重可以直接复用。

### 3. 导入工作流

1. 将视频复制至 `ComfyUI/input/`，例如[样例视频 birds.mp4](examples/birds.mp4)。
2. 重启 ComfyUI，导入 [VOVR-Stream.json](examples/VOVR-Stream.json)，或在 `video/upscaling` 分类中添加 **VOVR-Fast • Stream Video**。
3. 设置视频相对路径、倍率、设备与内存预算。CUDA 选择 `comfy_cuda`，CPU 选择 `cpu`。
4. 执行工作流。成片保存至 `ComfyUI/output/vovr_stream/`，节点返回文件路径。

## 参数

| 参数 | 作用 |
| --- | --- |
| `scale` | 1× 修复、2× 或 4× 超分 |
| `device` | CPU 或 ComfyUI 选择的 CUDA 设备 |
| `ram_budget_mib`、`vram_budget_mib` | 内存与显存规划目标 |
| `tile_size`、`overlap` | 输出空间分块尺寸与重叠宽度 |
| `audio` | 自动、原音轨复用、AAC 转码或静音 |
| `reader` | 常规 PyAV 或预览版 AVC/AAC MP4 分页读取 |

当前处理本地固定分辨率 SDR 视频，输出 H.264 MP4。[技术说明](REVIEW.md)包含资源规划、媒体兼容及验证范围。

## Python 集成

可将流式核心集成到其他 Python 项目：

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

返回完成封装的 MP4 路径，并支持进度和取消回调。完整签名见 [API](vovr_stream/api.py)。

## 致谢

项目基于 [VOVR](https://github.com/PolyU-VCLab/VOVR) 的 VOVR-Fast、时序注意力、TAE-bi 与 LRDec，视觉条件使用 [DINOv2](https://github.com/facebookresearch/dinov2)。模型转换文件来自 [VOVR-Fast-ComfyUI](https://huggingface.co/suigintoudesu/VOVR-Fast-ComfyUI)。感谢上游作者的研究与开源贡献。

新增实现采用 MIT 许可证，上游组件保留原许可证与署名。详见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE.md)。
