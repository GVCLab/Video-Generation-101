# 手册使用说明

## 1. 按工作目标查阅

| 工作目标 | 建议步骤 | 交付记录 |
|---|---|---|
| 核对实验 | 复现实验时，先查[资源版本](../resources/release-audit.md)，再按[推理实现](generative-models/cogvideox-implementation.md)或[训练工程](generative-models/video-training-engineering.md)运行。输出异常时可查[参数对照与失败分析](video-comparisons.md)。 | 记录模型版本、配置与实测范围 |
| 理解视频表示基础 | [数字视频与深度学习直觉](fundamentals-primer.md) → [视频生成入门](getting-started.md) | 算出帧数和像素数，解释训练与生成的区别 |
| 理解预训练 | [预训练](generative-models/video-pretraining.md) → [后训练](generative-models/video-post-training-alignment.md) | 解释一次参数更新及其数据和目标 |
| 做一次生成对照 | [动手实践](hands-on-lab.md) → [评测](evaluation.md) | 保存设置、输出与判断理由 |
| 查陌生术语 | [术语与符号速查表](glossary.md) | 确认术语在本章的含义 |
| 估算视频计算量 | [Token 与显存计算器](../assets/token-calculator/index.html) → [Video DiT](generative-models/video-dit-backbones.md) | 对比两组设置，区分矩阵估计与实测显存 |
| 建立基础知识 | [入门](getting-started.md) → [方法分类](generative-models.md) → [任务定义](taxonomy.md) | 能描述输入、输出、条件和预测范围 |
| 实现或替换模型 | 任务章节 → [模型资源](../resources/open-models.md) → [系统组成](foundation-models.md) | 模型版本、输入输出规格、环境和运行配置 |
| 准备训练数据 | [数据处理](../resources/datasets.md) → 任务章节的数据要求 | 来源、处理配置、划分和版本清单 |
| 优化生成速度 | [成本分析](generative-models/inference-acceleration.md) → 对应优化方法 → [评测](evaluation.md) | 同质量约束下的延迟、吞吐、显存和成本 |
| 构建视频制作系统 | [智能体视频生成](agentic-video-generation.md) → [多镜头生成](tasks/story-multishot.md) → [应用验收](applications.md) | 规划、资产、状态、工具调用与失败恢复记录 |
| 检验研究结论 | 对应方法章节 → [评测](evaluation.md) → [文献索引](bibliography.md) | 对照、指标、采样预算、失败样本与结论范围 |

<a id="diagnostics"></a>

### 按故障现象查阅

先保存原始输入、模型版本、种子、输出和运行配置。每次只改变一个条件，记录问题首次出现在哪个环节。下表列出建议的排查顺序。

| 现象 | 优先做的对照 | 结果如何解释 | 相关章节 |
|---|---|---|---|
| 小物体消失、文字破碎 | 将原片、缩放后输入、仅经过编解码的重建片逐帧并排 | 缩放时已丢失就先查预处理。若只在重建后出现，查压缩和解码设置 | [视频表示](generative-models/video-tokenizers.md) · [重建示例](hands-on-lab.md) |
| 动作方向与提示不符 | 保存实际送入模型的文本，配对测试“向左”和“向右”，检查镜头是否移动 | 文本已被改写时先查条件链路。镜头运动时应相对背景判方向 | [文本条件](generative-models/text-conditioning.md) · [文生视频](tasks/text-to-video.md) |
| 加长视频后显存溢出 | 固定分辨率逐档增加帧数，分开记录生成循环与解码峰值 | 若峰值集中在解码，先检查分块解码。生成循环超限再核对序列长度和注意力实现 | [计算器](../assets/token-calculator/index.html) · [系统优化](generative-models/inference-acceleration/systems.md) |
| 采样步数减少但延迟变化小 | 预热后同步计时，拆分文本编码、网络调用、解码、导出 | 先核对实际调用次数，再看循环占比。循环仅占两成时，即使耗时减半，总耗时也只降一成 | [加速总览](generative-models/inference-acceleration.md) · [蒸馏](generative-models/inference-acceleration/distillation.md) |
| 量化后文件变小但推理没有变快 | 固定硬件和批量，核对算子、计算精度及反量化耗时 | 权重存储位数与执行精度可能不同，分开报告文件大小、峰值显存和延迟 | [量化](generative-models/inference-acceleration/quantization.md) |
| 长镜头中主体离场后身份变化 | 固定前缀和回访动作，分组改变遮挡时长，再单独改变可见历史长度 | 分别统计重新出现率和身份正确率，避免只保留成功回访片段 | [长视频](generative-models/long-video-generation.md) · [个性化](tasks/personalized-video-generation.md) |
| 动作改变后预测场景几乎不变 | 同一起点分别输入相反动作和空动作，检查时间戳及动作生效延迟 | 先排除输入错位，再按动作后的状态差异评估响应。画质分数无法单独回答该问题 | [动作条件预测](tasks/action-conditioned-prediction.md) · [世界模型协议](evaluation/world-models.md) |

## 2. 章节结构

方法章节按“范围与前置知识 → 数学或数据接口 → 处理流程 → 代表方法 → 配置与评测 → 故障诊断及限制”组织。资源章节提供带统计单位和版本的条目；时间线及阅读清单作为检索入口。无需按目录顺序逐章阅读。

示例设置用于说明实验如何设计。标为“实验设计示例”“尚未运行”的内容，不是公开数据集、标准协议或本仓库的实验结果。参数与通过阈值需根据具体任务确定，并在测试前固定。

<a id="chapter-ownership"></a>

### 2.1 分类轴与主要讲解章节

| 问题或共用内容 | 主要讲解章节 | 相邻章节保留的内容 |
|---|---|---|
| 数字视频、张量与网络学习的直觉 | [基础知识](fundamentals-primer.md) | 入门章串起生成过程 |
| 基础模型的训练更新、分桶与验证 | [预训练](generative-models/video-pretraining.md) | 数据章讲数据处理，系统章讲组件组合 |
| 梯度同步与中断恢复 | [训练工程](generative-models/video-training-engineering.md) | 预训练章说明训练目标和数据分布 |
| 真实推理管线与组件形状 | [CogVideoX-2B](generative-models/cogvideox-implementation.md) | 模型系统章比较不同组装方式 |
| 编码损失与提示执行 | [参数对照](video-comparisons.md) | 评测章说明统计协议 |
| 版本、下载与访问状态 | [发布核验](../resources/release-audit.md) | 数据和模型章讨论选择依据 |
| 参数含义与动手实验 | [实验指南](hands-on-lab.md) | 原理章提供推导，评测章说明如何比较 |
| 常用词、符号与内部编号 | [术语速查](glossary.md) | 各章保留局部定义 |
| 文字编码、条件注入和提示词改写 | [文本条件](generative-models/text-conditioning.md) | 文生视频章讲任务定义和证据 |
| 理解、生成、编辑怎样共享模型 | [统一多模态](generative-models/unified-multimodal-video.md) | 系统章列举集成方式 |
| 视频微调与条件适配 | [微调与适配](generative-models/video-finetuning-adaptation.md) | 后训练章讲偏好和强化学习 |
| 素材授权、检测与来源凭证 | [安全与伦理](safety-watermarking-ethics.md) | 应用和评测章添加场景检查 |
| 工具选择与工作流 | [工程生态](../resources/tools-and-ecosystem.md) | 数据与开放模型页描述具体资产 |
| 任务的输入、输出、条件与保持项 | [任务分类](taxonomy.md) | 任务专章展开张量、数据与失败条件 |
| C1–C9 能力的定义 | [能力地图](foundation-model-capabilities.md) | 任务、后训练、系统与评测表引用 C 编号 |
| 表示、分解、目标、骨干与部署五轴 | [生成原理总览](generative-models.md) | 分章展开对应轴；同一系统可跨轴组合 |
| latent、离散 code、压缩预算与 codec | [Tokenizer](generative-models/video-tokenizers.md) | 系统章保留接口和成本，变分章保留概率模型 |
| 时空网络、注意力、位置与条件融合 | [Video DiT](generative-models/video-dit-backbones.md) | 系统优化章保留硬件执行和端到端性能 |
| SFT、偏好、RL 与独立验收 | [后训练](generative-models/video-post-training-alignment.md) | 蒸馏章负责 teacher–student 目标与加速取舍 |
| 增加推理预算与执行一次的成本 | [推理时扩展](generative-models/test-time-scaling.md) / [推理优化](generative-models/inference-acceleration.md) | 前者比较预算—质量，后者分解每次执行成本 |
| 长度外推与长期漂移 | [长视频](generative-models/long-video-generation.md) | [流式](generative-models/causal-streaming-generation.md)负责因果输出、提交、时限；长视频无需实时 |
| 角色、道具、镜头边界与叙事状态 | [故事与多镜头](tasks/story-multishot.md) | [智能体制作](agentic-video-generation.md)负责工具调度、资产、预算和局部返工 |
| 预测状态、动力学、规划与观测校正 | [世界模型](world-models.md) | [动作条件预测](tasks/action-conditioned-prediction.md)负责动作/观测张量、时间轴与预测协议 |
| 预测如何参与动作产生与选择 | [WAM](world-action-model.md) | 级联、联合、在线/离线用途与消融集中维护 |
| 持续接收动作的生成环境 | [交互式世界生成](tasks/interactive-world-generation.md) | 动作接受、状态权威性、回访、记忆案例与交互故障 |
| 可执行规则与视觉接口 | [Coding World Model](coding-world-models.md) | 与制作脚本、潜在状态和程序执行推理分别比较 |
| 表征预测、约束正确与任务求解 | [JEPA](jepa.md) / [物理一致性](physical-consistency.md) / [视觉推理](video-reasoning.md) | 三者分别回答表示、约束和计算问题，不作为世界模型的升级顺序 |
| L0–L7 与通用评测口径 | [评测总览](evaluation.md) | [世界模型协议](evaluation/world-models.md)维护报告字段，任务章补专项实验 |
| 数据来源、切分、标注与版本 | [数据处理](../resources/datasets.md) | [基础模型系统](foundation-models.md)保留训练管线的组合及系统实例 |

### 2.2 章节复用规则

共用定义、完整推导和通用协议只在主要讲解章节展开；邻章保留理解本任务所需的简短说明与可点击入口。相同论文可出现在多个任务中，但实验条件、数值和来源必须明确；重复的背景介绍不能代替任务差异。旧页面和锚点保留为入口，转移技术段落时连同公式、图注、实验条件和引文一起处理。

## 3. 术语和符号

| 术语或符号 | 含义及使用规则 |
|---|---|
| 视频时间 $t$ | 真实帧、片段或环境步；单位需在任务中说明 |
| 生成时间 $\tau$ | 去噪、流积分或其他生成迭代轴；与视频时间分开 |
| $x$、$z$、$c$、$a$ | 通常为视频、潜在表示、条件、动作；以各章的局部定义为准 |
| token | 指定是离散代码、连续潜变量位置还是 Transformer 的图像块单元 |
| 模型 / 检查点 / 系统 | 网络及训练方法 / 固定参数版本 / 包含前后处理、工具和服务的整体 |
| 帧率 | 区分视频播放 FPS、模型生成吞吐 FPS 和用户实际收到视频的速率 |
| 实时 | 在指定硬件、并发和时限内满足响应要求；高平均 FPS 本身不足以证明实时 |
| 开放 | 分别注明论文、代码、权重、数据索引、标注和媒体是否发布 |
| 来源可核查性与能力证据 | 来源用发表入口、预印本、机构展示及 artifact 状态描述；L0–L7 描述实验支持的行为。历史 A–D 仅表示可核查维度；WM、VP、IW 是协议字段编号，不是能力排名 |
| L0–L7 | [评测章节](evaluation.md)的手册内部报告约定，不是社区标准或统一排名 |

章节中的英文论文名、模型名和指标名保留官方拼写。同一符号在不同论文中可能具有不同含义，引用公式时必须连同其定义阅读。

## 4. 结果与来源的解释

- **作者报告：** 数字来自论文、技术报告或官方项目，解释范围受原实验设置限制。
- **本仓库复现：** 只有提供运行配置、结果文件与可复查记录时使用该表述。资料整理或链接检查不构成模型复现。
- **方法解释：** 对已有机制的整理应保留出处；比较或推导应说明假设。
- **建议实验：** 给出可执行步骤和失败条件，实际效果仍待实验验证。

引用年份区分预印本初次公开与正式发表。资源可用性、服务状态和许可证按条目注明的日期理解；原资料覆盖日期不等于全部事实最近一次核验日期。使用动态资源前，应查阅该条目链接的官方页面。

## 5. 配置与结果记录

完成一次训练、推理或评测时，至少保存下列信息。此表是记录模板，不要求所有方法具有相同参数。

| 类别 | 必填信息 |
|---|---|
| 任务 | 输入条件、输出尺寸、时长、帧率、内容保持约束 |
| 数据 | 来源与版本、划分单位、预处理、去重、测试集隔离 |
| 模型 | 检查点版本或哈希、代码版本、精度、适配或微调方式 |
| 推理 | 采样器、步数、引导强度、种子、候选数、选择器 |
| 系统 | 硬件、软件版本、批量、并发、冷启动或预热方式 |
| 结果 | 指标实现、统计单位、重复次数、不确定性、失败样本 |
| 成本 | 端到端延迟、吞吐、显存、模型调用数及其他工具费用 |

## 6. 内容维护

新增条目须有可核验的一手来源。先确认对象是否实际存在，再核对名称、任务、机制和实验条件；资源条目另查发布内容。修订记录保存在仓库的 `sources/`，不作为技术正文或搜索结果的主体。贡献与检查流程见[贡献指南](../CONTRIBUTING.md)。
