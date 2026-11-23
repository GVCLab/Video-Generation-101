# 2026-11-23 交互世界、行动与实时推理补充

范围：在既有章节中补充与交互生成、世界状态、机器人行动及实时服务直接相关的近期工作，并修复过时动态状态。以作者论文和官方技术报告为主；这是定向更新，不是全领域系统综述。未下载或运行模型，未独立验证性能、成本、硬件或许可证。

| 主题 | 一手材料 | 本次用于支持的事实及边界 |
|---|---|---|
| Sora 状态 | [OpenAI 帮助页](https://help.openai.com/en/articles/20001152-what-to-know-about-the-sora-discontinuation) | 区分 Web/app（2026-04-26）与 API（2026-09-24）停用。 |
| Genie 4 | [发布说明](https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/)；[模型页](https://deepmind.google/models/genie/)；[模型卡](https://deepmind.google/models/model-cards/genie-4/) | 原生音视频、交互和限制采用官方描述；产品访问随地区、账号等变化。原 Genie 3 动态模型页已更新为 Genie 4，历史引用改为 Genie 3 发布文。 |
| Hy-Nomas | [技术报告](https://arxiv.org/abs/2610.36729) | 分段因果注意力、不同时间窗口的动作指令、相机控制与训练；代码和权重仅按作者报告，许可证未独立核验。 |
| Praxis-1 | [技术报告](https://runway.com/research/praxis-1-video-pretraining-to-robot-control)；[发布说明](https://runway.com/news/company-news/praxis-1-is-now-available) | 分块视频和动作专家；RoboLab-120 的 555/1200 是作者特定模拟实验；开放状态按官方公告。 |
| Code World Model 2.0 | [预印本](https://arxiv.org/abs/2611.22925) | proxy 条件、双向与四步流式渲染、自生成历史训练，长时结果限所报告场景。 |
| WM^MLLM | [预印本](https://arxiv.org/abs/2611.24193) | 全景、修订历史与候选编辑检查；回访和局部不变属于状态表示及写入机制的性质。 |
| Runway Characters | [系统报告](https://runway.com/news/research/real-time-video-at-batch-size-one) | 704×1088、24 fps、四张 H100、缓存与并行优化及对话延迟；都是作者报告，不外推到其他系统。 |

检查日期：2026-11-23。此文件记录资料依据，正文原有资料快照不因此被整体刷新。

## 入门说明与开放模型补充

- 根据[图像到视频专题](../docs/tasks/image-to-video.md)的条件输入说明，将入门页中“图生视频都以带噪参考图为起点”的表述改为多种条件化方式；去噪步骤的构图、运动、细节顺序仅作直觉示意。
- 2026-11-23 回读 [Hy-Nomas 官方代码仓库](https://github.com/Tencent-Hunyuan/Hy-Nomas)、[权重入口](https://huggingface.co/tencent/Hy-Nomas)和[评测数据入口](https://huggingface.co/datasets/tencent/Hy-Nomas-Bench)。仓库描述推理、LoRA 和交互 demo，并称低显存模式可在单张 RTX 4090 上运行；未下载或运行，不对权重可用性、具体许可和性能给出独立保证。
