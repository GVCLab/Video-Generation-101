# 视频生成开源工具与工程生态

模型权重不会自己把素材整理成数据，也不会替你记录生成结果。按“**读素材 → 准备输入 → 运行模型 → 保存成片 → 检查结果**”选工具，比一次安装整个生态更容易上手。工具代码、模型权重、插件和素材的许可证应分别检查。

## 1. 视频读写和数据准备

| 工具 | 先解决哪一步 | 需要核对 |
|---|---|---|
| [FFmpeg](https://ffmpeg.org/documentation.html) / ffprobe | 查看视频及音轨、裁切、转码、改变帧率或重新封装 | 改帧率是否丢帧或补帧，声画时间戳是否变化；容器和编码不同 |
| [PyAV](https://pyav.org/docs/stable/) / [Decord](https://github.com/dmlc/decord) | 在 Python 中读取帧和批量取样 | 解码顺序、颜色空间、帧时间与可变帧率；TorchVision 老项目的读写接口要按版本查看 |
| [PySceneDetect](https://www.scenedetect.com/docs/) | 找到候选切镜位置，用于拆成训练片段 | 闪光、快速运动、叠化可能影响边界检测，抽样回看 |

质量、运动和文字描述应在切分后抽检，再去重并隔离验证集，详见[数据处理](datasets.md)。

## 2. 推理与可视化

- **[Diffusers](https://huggingface.co/docs/diffusers/)**：用 Python 保存模型版本、采样器和种子，方便批量做对照；不同 pipeline 的参数和输出格式不一定相同。
- **[ComfyUI](https://docs.comfy.org/)**：适合把流程画出来。沿“文本编码 → 采样 → VAE 解码”连线，看看在哪一步换参考图或改变输出；保存工作流和节点版本。只加载来源可信的自定义节点，节点本质上可执行代码。
- **[Gradio](https://www.gradio.app/docs)**：适合给自己的推理脚本加演示界面。查看是否公开分享、是否保存输入和上传素材；课堂演示默认使用可公开素材。

## 3. 训练、适配与执行加速

| 需求 | 工具或路线 | 注意事项 |
|---|---|---|
| 从基础模型做低秩适配 | [PEFT](https://huggingface.co/docs/peft/)、官方训练器，如 Open-Sora、LTX 的训练入口 | 先确认骨干、权重和目标层受支持；见[开放模型](open-models.md)和[微调](../docs/generative-models/video-finetuning-adaptation.md) |
| 多卡训练与参数分片 | [PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html)、[DeepSpeed](https://www.deepspeed.ai/)、[Accelerate](https://huggingface.co/docs/accelerate/) | 启动工具与分片算法不是同一概念；记录精度、梯度累积、设备数和通信 |
| 长序列与高吞吐 | [xDiT](https://github.com/xdit-project/xDiT)、[FastVideo](https://github.com/hao-ai-lab/FastVideo)，以及 Ring Attention、Ulysses 等并行思路 | 并行改变设备间工作分配，不一定降低总计算；缓存或稀疏近似应另测输出变化 |

进一步阅读[推理执行系统](../docs/generative-models/inference-acceleration/systems.md)。速度比较要使用一致的硬件、尺寸和帧数，并说明是否含解码、传输和预热。

## 4. 评测与诊断

| 问题 | 起点 | 不能单独回答什么 |
|---|---|---|
| 条件、质量和时间一致性 | [VBench](https://github.com/Vchitect/VBench) 与人工逐项核查 | 总分不能代替事件顺序或指定任务的成功率 |
| 运动方向、遮挡和对象轨迹 | [RAFT](https://github.com/princeton-vl/RAFT) 光流、[CoTracker](https://github.com/facebookresearch/co-tracker) 点跟踪 | 估计结果不是物理真值；遮挡、运动模糊及生成伪影会影响结果 |
| 口型同步 | [SyncNet](https://github.com/joonson/syncnet_python) 等同步评分器 | 不代替语言分组、人评和对编码偏移的检查 |
| 重建或分布差异 | PSNR、SSIM、LPIPS、FVD 的固定实现 | 对不齐的参考不能直接做像素比较；分布指标需报告样本数与特征提取配置 |

见[视频评测](../docs/evaluation.md)。保留每次候选、真实输出与失败样例，不只截取最佳一帧。

## 5. 第一套工具怎么选？

| 读者 | 最小组合 |
|---|---|
| 大一学生 | Python + PyTorch 的 CPU 小实验；理解后再选 Diffusers 或 ComfyUI |
| 创作者 | 可信的节点工作流 + FFmpeg/剪辑软件 + 授权与标识检查 |
| 单卡微调 | 官方训练器 + 版本化数据清单 + 固定验证集 |
| 研究者 | 固定代码和依赖 + 可重复评测脚本 + 分项成本与失败日志 |

动手起点是[实践与参数指南](../docs/hands-on-lab.md)，发布前看[负责任使用清单](../docs/safety-watermarking-ethics.md)。
