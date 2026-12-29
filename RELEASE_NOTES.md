# VOVR-Stream v0.1.0-alpha

**内部审阅稿 · Internal review draft**

- VOVR-Fast 的流式执行路径。逐段解码、按需生成条件与噪声、持续复用每层 K/V，完成的画面直接写入 MP4。
- 默认提供单个 ComfyUI 节点和工作流，其他 Python 宿主可调用 `vovr_stream.restore_video`。
- 常规读取为默认选项。非分片 AVC / AAC-LC 的按需索引读取仅供预览。
- 既有引擎完成了 300 帧与 4,500 帧对照和 37 帧 1080p 输出。集成后只进行了静态和模拟宿主检查。未在实际 ComfyUI 中运行模型。

Streaming inference for VOVR-Fast with continuous per-layer K/V history, rolling visual conditions and incremental MP4 output. ComfyUI is the default integration, with a reusable Python engine. The optional AVC / AAC-LC MP4 cursor remains a preview. The prior engine runs cover 300 frames, 4,500 frames and a separate 37-frame 1080p output. Real ComfyUI inference remains unverified.

[Review scope](REVIEW.md) · [Model files](MODELS.md) · [Licensing](NOTICE.md)
