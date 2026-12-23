# Video Generation 101：视频生成技术手册

_Created by Codex and <a href="https://vinthony.github.io/">Xiaodong Cun (Corresponding Author)</a>, from <a href="https://gvclab.github.io/">GVC Lab, Great Bay University</a>_

[在线阅读与搜索](https://gvclab.github.io/Video-Generation-101/) · [手册使用说明](docs/manual-guide.md) · [贡献指南](CONTRIBUTING.md)

从一句“红球滚进蓝盒子”开始。模型怎样把文字变成连续画面？如果画面里有红球，却看不到它进入盒子，怎样判断是哪一步出了问题？

## 使用方法

| 我想弄明白 | 从这里开始 | 读完试一试 |
|---|---|---|
| 视频是怎样生成的？ | [视频生成入门](docs/getting-started.md) → [方法分类](docs/generative-models.md) | 解释训练和生成时分别在更新什么 |
| 怎样选模型？ | [任务接口](docs/taxonomy.md) → [开放模型](resources/open-models.md) → [版本核验](resources/release-audit.md) | 写下输入、输出和必须满足的约束 |
| 怎样读懂实现？ | [CogVideoX 组件与张量](docs/generative-models/cogvideox-implementation.md) → [训练与断点恢复](docs/generative-models/video-training-engineering.md) | 追踪一次推理的张量形状，列出恢复训练所需的状态 |
| 怎样判断动作成功？ | [红球入盒的实验记录](docs/video-comparisons.md) → [评测方法](docs/evaluation.md) → [故障排查](docs/manual-guide.md#diagnostics) | 分开检查物体出现、运动方向和最终位置 |

系统学习可按[六条阅读路线](docs/reader-guides.md)选课。查论文时可从[阅读清单](docs/reading-list.md)或[方法与实验索引](docs/timeline.md#method-evidence)进入。

## 内容目录

| 板块 | 先读 | 分组与后续入口 |
|---|---|---|
| 基础知识 | [视频与深度学习基础](docs/fundamentals-primer.md) | [动手实践](docs/hands-on-lab.md) · [预训练](docs/generative-models/video-pretraining.md) · [术语与符号](docs/glossary.md) |
| 使用与索引 | [使用说明与章节分工](docs/manual-guide.md) | [入门](docs/getting-started.md) · [阅读路线](docs/reader-guides.md) · [任务接口](docs/taxonomy.md) · [能力地图](docs/foundation-model-capabilities.md) |
| 生成原理 | [五轴方法总览](docs/generative-models.md) | 表示与骨干（[Tokenizer](docs/generative-models/video-tokenizers.md)、[DiT](docs/generative-models/video-dit-backbones.md)）；分解与递推（[自回归](docs/generative-models/autoregressive-generation.md)、[掩码](docs/generative-models/masked-generation.md)、[递归](docs/generative-models/recurrent-prediction.md)）；目标与过程（[变分](docs/generative-models/variational-generation.md)、[对抗](docs/generative-models/adversarial-generation.md)、[扩散](docs/generative-models/diffusion-models.md)、[Flow/Consistency](docs/generative-models/flow-consistency-models.md)） |
| 训练、推理与系统 | [系统组成](docs/foundation-models.md) | [后训练](docs/generative-models/video-post-training-alignment.md) · [长视频](docs/generative-models/long-video-generation.md) · [因果与流式](docs/generative-models/causal-streaming-generation.md) · [推理预算](docs/generative-models/test-time-scaling.md) · [执行优化](docs/generative-models/inference-acceleration.md) · [智能体制作](docs/agentic-video-generation.md) |
| 任务与应用 | [任务分类](docs/taxonomy.md) | 创作输入与输出；控制、主体与叙事；编辑、恢复与补全；预测与交互接口。按输入输出进入专章，再到[应用设计](docs/applications.md)组合系统 |
| 世界建模、行动与推理 | [世界模型基础](docs/world-models.md) | 表示与动力学（[JEPA](docs/jepa.md)、[Coding World Model](docs/coding-world-models.md)）；行动耦合（[WAM](docs/world-action-model.md)）；约束与求解（[物理一致性](docs/physical-consistency.md)、[视觉推理](docs/video-reasoning.md)） |
| 评测与资源 | [评测总览](docs/evaluation.md) | [世界模型协议](docs/evaluation/world-models.md) · [数据](resources/datasets.md) · [开放模型](resources/open-models.md) · [时间线](docs/timeline.md) · [论文导读](docs/reading-list.md) · [文献索引](docs/bibliography.md) |
| 补充专题 | [文本编码与提示词条件](docs/generative-models/text-conditioning.md) · [统一多模态理解与生成](docs/generative-models/unified-multimodal-video.md) | [微调与参数适配](docs/generative-models/video-finetuning-adaptation.md) · [安全、水印与伦理](docs/safety-watermarking-ethics.md) · [工程工具生态](resources/tools-and-ecosystem.md) |

分类依据和共用公式见[章节分工表](docs/manual-guide.md#chapter-ownership)。例如，一个模型可以同时采用扩散目标、DiT 骨干和流式部署。

## 技术说明与实验示例

[流匹配采样回放](assets/handbook/flow.html)展示 CPU 示例从噪声到运动轨迹的 32 次更新。见[运行记录与逐帧分析](docs/hands-on-lab.md#results)。

[视频 Token 与显存计算器](assets/token-calculator/index.html)：输入视频尺寸、VAE 压缩倍数和网络分块大小，比较 token 数与注意力成本。结果是教学估计，不代表实测 GPU 峰值显存。

[Forcing Atlas：交互原理实验室](assets/forcing-atlas/index.html)梳理 Diffusion Forcing、Self Forcing 及其训练与推理分支，提供噪声、历史、滚动窗口、梯度、蒸馏、缓存、推测与规划的 8 个动画实验；39 篇论文核验至 2026-12-04。

实验数字的来源、适用范围和记录模板见[手册使用说明](docs/manual-guide.md)。

## 仓库文件

![Coding Agents 与研究员的职责分工](assets/coding-agents-researcher-workflow.png)

| 路径 | 内容 |
|---|---|
| `docs/` | 原理、任务、系统与评测章节 |
| `resources/` | 模型和数据资源 |
| `bibliography/` | 结构化文献元数据 |
| `assets/` | 图表与网页资源 |
| `sources/` | 来源记录、核验笔记与历史修订资料 |
| `scripts/` | 构建与检查工具 |

贡献前请阅读[贡献指南](CONTRIBUTING.md)。

## 引用

如果本仓库对您的研究、教学或项目有帮助，欢迎引用：

```bibtex
@software{video_generation_101_2026,
  title = {Video Generation 101: From Pixel Animation to World Model},
  author = {Cun, Xiaodong and Video Generation 101 contributors},
  year = {2026},
  version = {0.1.0},
  url = {https://github.com/GVCLab/Video-Generation-101}
}
```

完整引用元数据请参见 [CITATION.cff](CITATION.cff)。

## 许可

本仓库以 [MIT License](LICENSE) 发布。论文、数据集、模型及第三方材料仍遵循各自的许可证和使用条款。
