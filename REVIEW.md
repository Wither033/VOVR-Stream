# VOVR-Stream v0.1.0-alpha · 审阅说明

仓库主体为 **VOVR-Fast 流式推理实现**。默认集成是 ComfyUI。Python 模块 `vovr_stream` 不导入 ComfyUI，可以嵌入其他宿主。根目录下的 `__init__.py` 和 `nodes.py` 负责 ComfyUI 适配。没有独立应用或命令行入口。

## 建议阅读顺序

| 文件 | 审阅重点 |
|---|---|
| [vovr_stream/api.py](vovr_stream/api.py) | `restore_video` 的参数、权重校验和执行生命周期。每个文件单独创建时序状态。 |
| [engine.py](vovr_stream/engine.py) · [windows.py](vovr_stream/windows.py) | 由 12 帧编码前瞻、每次 2 个潜帧与最多 2 个历史潜帧确定当前计算范围。独立计算绝对时间相位，不回绕原 1,024 位置表。 |
| [tiles.py](vovr_stream/tiles.py) · [models.py](vovr_stream/models.py) | 对齐画布，每个潜帧只抽一次全局噪声，按块裁剪。DINO 按 0、1、5、9……取各组首帧，合并当前窗与历史。潜空间和输出像素按真实重叠融合。 |
| [media.py](vovr_stream/media.py) · [mp4.py](vovr_stream/mp4.py) · [reader.py](vovr_stream/reader.py) | 独立音频游标、PTS 和末帧时长、AAC 预滚及裁尾。先写媒体片段，在磁盘上分表生成普通 MP4 索引。按需输入游标可选。 |
| [resources.py](vovr_stream/resources.py) | 估算可驻留层数与缓存位置。保留主机和 GPU 余量。不会设置全局 PyTorch 分配上限、清空其他模型或调整宿主线程数。 |
| [upstream/](vovr_stream/upstream/) · [NOTICE.md](NOTICE.md) | 上游推理子集、发布参数、改动说明、原作者署名和许可。 |
| [nodes.py](nodes.py) · [示例工作流](examples/VOVR-Stream.json) | 从 ComfyUI 输入目录解析视频，处理取消与进度，生成唯一目标名并返回字符串路径。 |
| [tests/test_contract.py](tests/test_contract.py) | 轻量导入与节点接口测试。模拟宿主和文件调度，不执行超分。 |
| [MODELS.md](MODELS.md) · [weights.json](vovr_stream/weights.json) | 固定修订、文件名、字节数与 SHA-256。 |
| [pyproject.toml](pyproject.toml) · [requirements.txt](requirements.txt) | 独立 Python 包与 ComfyUI 集成的依赖边界。分发元数据按 PEP 440 使用 0.1.0a0。 |

## 验证边界

**既有真实模型结果**见[已精简的原始计数与媒体校验值](review/engine-runs.json)。长短两次均为 VOVR-Fast BF16、TAE-bi、DINOv2-B/14 和 LRDec，完整 30 层，普通 PyAV 读取，GPU 保存 K/V，输出使用 H.264 和原 AAC。运行环境为 Windows、Python 3.13.11、PyTorch 2.13.0+cu130、PyAV 19.0.1。峰值取该进程的工作集高水位，包含模型载入。两次均在第 25 个输入帧后开始返回画面。

- 300 → 4,500 帧时，峰值 RSS 1,545.8 → 1,553.0 MiB。长片经过 1,126 个潜帧位置、563 个窗口，读到 EOF 前已写出 40,767,305 字节。复核了 4,500 个视频时间戳、7,040 个 AAC 包和每声道 7,207,200 个采样。
- 37 帧 1080p 是单独的短片验证，使用 15 个空间块、CPU 暂存状态。未测长时间 1080p 或 4K。早期完整 CPU 路径仅生成过 6 帧小尺寸静音片。
- 可选 `mp4_cursor` 完成过 300 帧推理，峰值 RSS 1,541.9 MiB。4,500 帧输入的媒体读取已单独核对，整链路复跑因显存压力中止。常规读取器可能保留与时长有关的容器索引。
- 上游同顺序和同噪声的整片数组对照曾在四个短例得到一致的 8 位像素。一次改变批次形状的并行 BF16 对照超过预设误差阈值。这里不承诺不同批次、设备或上游全片随机序列的逐像素复现。

**本次仓库整理**仅检查源码语法、包导入、[ComfyUI 节点接口](https://docs.comfy.org/custom-nodes/backend/server_overview)、[官方工作流 1.0 Schema](https://docs.comfy.org/specs/workflow_json)、模拟分派和取消。未在真实 ComfyUI 中加载权重或实际排队。未构建或发布安装包。未把尚缺整链路验证的紧凑投影缓存、运行中动态迁移、CPU 按层映射及延迟展开带入此版本。

**审阅后仍待验证**的内容包括真实 ComfyUI 加载和画布显示、实际排队生成、在宿主内取消时的清理、与其他已加载模型共存时的资源预算，以及抽取后用相同样片重复底层验收。
