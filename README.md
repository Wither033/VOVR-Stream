# VOVR-Stream

[English](README.en.md) · [模型下载与校验](MODELS.md) · [示例工作流](examples/VOVR-Stream.json) · [审阅说明](REVIEW.md)

**v0.1.0-alpha · 内部审阅版**

**VOVR-Stream 是 [VOVR-Fast](https://github.com/PolyU-VCLab/VOVR) 的长视频流式推理实现。** 它从本地文件逐段解码，只构造当前窗口需要的视觉条件和噪声。每个空间块的编解码状态和 30 层 K/V 缓存跨窗口保留，画面一旦完成就送入编码器。整个过程沿同一时间轴推进，无需手动切片、重置模型或拼接视频。

贡献集中在贯穿媒体读写和模型推理的调度、内存控制与同步。原有 VOVR-Fast 权重、窗口注意力、TAE-bi 和 LRDec 来自上游。默认通过 **ComfyUI** 使用，图里只传入、传出视频路径。其他宿主可以直接导入独立的 [Python 核心](vovr_stream/api.py)。

## 已有实测

以下是**抽取为节点之前的底层引擎**结果。常规读取路径，同一段 CC0 素材，256×144 → 512×288，2×，RTX 4060 Ti 8 GB，主机内存 32 GB。

| 输入 | 峰值进程 RSS | PyTorch 峰值预留显存 | 时序窗口 |
|---|---:|---:|---:|
| 300 帧，10.01 秒 | 1,545.8 MiB | 4,076 MiB | 38 |
| 4,500 帧，150.15 秒 | 1,553.0 MiB | 4,076 MiB | 563 |

长片把相同素材重复 15 次，峰值进程 RSS 增加 **7.2 MiB**。参考帧队列峰值均为 26 帧。长片在读完输入前已返回 4,479 帧，562 个后续窗口复用了时间缓存。重新解码检查了两份成片，视频 PTS 和复用的 AAC 包时间戳偏差均为零，压缩音频载荷和解码 PCM 均一致。

另一次 960×540 → 1920×1080 的实测使用 15 个空间块、37 帧，峰值进程 RSS 为 10,611.8 MiB。分辨率和空间块数量明显影响内存。以上数字不能直接当作 ComfyUI 总进程内存或默认 CPU 路径的用量。

**节点接入仅做了静态检查和模拟宿主验证。** 尚未在真实 ComfyUI 中排队运行模型。当前证据不支持画质提升、4K 或任意片长保证。详见[审阅范围与实测记录](REVIEW.md)。

## 默认用法 · ComfyUI

1. 将整个仓库目录放入 `ComfyUI/custom_nodes/VOVR-Stream`。在 ComfyUI 自己的 Python 环境中安装 [requirements.txt](requirements.txt) 所列依赖。保留现有 PyTorch，建议 2.5 或更高版本。PyAV 需要支持 H.264 编码器 libx264 和 AAC。
2. 按[模型清单](MODELS.md)将四个固定版本的 safetensors 放入 `ComfyUI/models/vovr_stream/`。节点在执行时校验字节数和 SHA-256。它不会自动下载权重。
3. 把[小样片](examples/birds.mp4)复制到 `ComfyUI/input/birds.mp4`，重启 ComfyUI，将 [VOVR-Stream.json](examples/VOVR-Stream.json) 拖到画布。也可在 `video/upscaling` 中搜索 **VOVR-Fast • Stream Video**。
4. 使用自己的视频时，把 `video_path` 填为相对于 ComfyUI 输入目录的路径，例如 `clips/原片.mp4`。选好倍率与资源预算后排队运行。每次成功运行都会在 `ComfyUI/output/vovr_stream/` 生成新 MP4。节点通过 `video_path` 字符串输出返回该文件的绝对路径。

## 参数

| 控件 | 行为 |
|---|---|
| `video_path` | 仅限输入目录内的本地视频，支持 MP4、MOV、M4V、MKV、WebM、AVI。拒绝目录越界、绝对路径和网址。 |
| `scale` | 默认 2×，可选 4× 或 1× 同尺寸处理。 |
| `device` | 默认 `cpu`，使用完整 FP32 路径，速度较慢。显式选择 `comfy_cuda` 才会请求 ComfyUI 选定的原生 BF16 CUDA 设备。 |
| `ram_budget_mib` | 本任务估算 RAM 预算。0 根据当前可用量计算，计划至少保留 4 GiB 给其他工作。CPU 路径还要容纳展开后的模型。 |
| `vram_budget_mib` | CUDA 规划目标，默认 4,608 MiB。0 按空闲量估算，上限 6,400 MiB。按预算选择常驻层数和缓存位置。两项预算都不是操作系统强制限额。 |
| `tile_size` / `overlap` | 输出空间的块边长与重叠宽度，默认 512 / 128。两者均以 16 像素为步长，重叠要小于块边长。减小块会降低单次计算压力，也可能增加总块数。 |
| `audio` | `auto` 复用与 MP4 兼容的音轨，其他转 AAC。也可选 `copy`、`aac` 或 `none`。只有直接复用时才保留原压缩音频。 |
| `reader` | 默认 `standard` 使用常规 PyAV 读取。预览选项 `mp4_cursor` 按需访问非分片 MP4 的采样表，仅支持单条 avc1 视频和至多一条常规 AAC-LC 音轨。无法识别的布局会提示改用常规读取。 |

## 其他 Python 宿主

将仓库根目录加入宿主的模块搜索路径，或将 `vovr_stream/` 连同权重清单和附带的许可文件一并集成。需要 Python 3.11+、PyTorch 及上述运行依赖。核心不导入 ComfyUI。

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

目标路径必须是新的 MP4 文件。成功后返回 `pathlib.Path`。可传入 `report(value)` 接收 0 至 1000 的进度，或传入 `interrupt()` 抛出异常来取消任务。

## 范围

- 面向可寻址、固定分辨率的 SDR 视频。输出为 8 位 H.264 MP4。按原显示时间间隔写入，起点按源容器时钟归一化。PQ / HLG 需预先转换。字幕、附件和章节不会复制。
- 当前缓存大小由画布、空间块、模型和有限的时间窗口决定。常规读取器仍可能持有随片长增长的容器索引。预览读取器的完整模型实测覆盖 300 帧。4,500 帧复测因显存余量不足退出。
- 处理中会在输出目录生成临时文件，完成封装和磁盘索引后再交付。取消或常规失败时清理本次未完成文件。没有断点续跑。
- 本实现沿用 VOVR-Fast 权重。关于原作者、第三方组件及 CC0 素材，见 [NOTICE.md](NOTICE.md) 和 [LICENSE](LICENSE)。
