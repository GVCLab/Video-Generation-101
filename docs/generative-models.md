# 视频生成模型分类与基础

> **3 分钟直觉导读**　用橘猫短片拆一个系统：它在像素还是压缩表示里工作？整段一起生成，还是一段段续写？训练时预测什么？哪种网络来算？成片何时交给用户？这些是五个不同的选择。比如，同一个 Transformer 可以处理带噪画面，也可以预测下一个 token。先练习描述这五个选择，再记模型名；否则容易把骨干、训练目标和交付方式当成互斥类别。

从表示、概率分解、训练目标、骨干网络和部署方式五个维度组织视频生成方法。

**前置知识：** 概率分布、神经网络基础。

**使用步骤：** 确定视频表示及预测变量 → 识别概率分解和训练目标 → 结合骨干与部署约束选择对应专题。

分析具体系统时，可进一步核对[文本条件如何注入](generative-models/text-conditioning.md)、[预训练如何更新参数](generative-models/video-pretraining.md)和[统一多模态架构如何共享表示](generative-models/unified-multimodal-video.md)。

> 一手来源审计截至 **2026-08-30**。本章把 representation、factorization、objective、backbone 和 deployment 分成五个交叉分类轴；2026 年尚未正式发表的系统只按作者技术报告解释，不把演示或作者自报速度当作独立复现。

视频生成模型不是只能贴一个“VAE”“自回归”“Diffusion”“Flow”或“Streaming”标签。一个真实系统通常同时回答五个不同问题：

```math
\text{system configuration}
=
(\text{representation},
\text{factorization},
\text{objective},
\text{backbone},
\text{deployment}).
```

这五个轴在分析上可分，却不表示统计独立或任意笛卡尔积都可实现：离散 token 通常对应分类式目标，连续状态才适合直接学习 score/velocity；因果分解还会约束可用骨干、缓存方式与流式部署。五轴的用途是拆开问题、显式写出兼容约束，而不是宣称所有取值可以自由拼装。

例如，NOVA 是**连续 latent 表示**、**帧间与帧内集合式自回归分解**、**逐 token diffusion loss**和 Transformer 的组合；Pyramidal Flow 把**连续 latent**、**时间金字塔自回归**、**flow matching**与 DiT 组合；CausVid 则把双向视频 diffusion teacher 蒸馏成**时间因果**、**少步** student [[21]](#ref-21) [[20]](#ref-20) [[23]](#ref-23)。用五轴配置描述这些系统，可以同时说明它们生成什么、如何分解联合分布、怎样训练、由什么网络实现，以及以何种方式输出。

<details markdown="1">
<summary><strong>展开：全库专题直达导航</strong></summary>

本章建立全局地图。连续/离散表示、压缩指标、因果 codec 与实际 bitstream 的边界见[视频 Tokenizer 与生成式压缩专章](generative-models/video-tokenizers.md)，ELBO、learned prior 与随机未来见[变分生成专章](generative-models/variational-generation.md)；DDPM、score、SDE/PF-ODE 的完整推导见[扩散模型专章](generative-models/diffusion-models.md)；FM、RF、Consistency、Shortcut 与 DMD 的差异见[Flow 与 Consistency 专章](generative-models/flow-consistency-models.md)；latent patch、full/factorized/window/sparse/linear attention、条件融合、3D 位置、noise-time MoE、并行与 cache 的分项分析见[Video DiT 与骨干扩展专章](generative-models/video-dit-backbones.md)；跨环节成本分析与六类加速方法见[压缩与推理加速综述导航](generative-models/inference-acceleration.md)，并可分别进入[蒸馏](generative-models/inference-acceleration/distillation.md)、[量化](generative-models/inference-acceleration/quantization.md)、[模型剪枝](generative-models/inference-acceleration/pruning.md)、[Token/注意力稀疏](generative-models/inference-acceleration/sparsity.md)、[缓存与复用](generative-models/inference-acceleration/caching.md)及[底层算子、并行与在线服务](generative-models/inference-acceleration/systems.md)综述；如何用多候选、验证器、轨迹搜索与临时适配把额外推理预算换成质量，见[Test-Time Scaling 专章](generative-models/test-time-scaling.md)；fixed-long、length extrapolation、open-horizon、长期记忆与随时间退化的证据见[长视频生成专章](generative-models/long-video-generation.md)；SFT、reward model、DPO/RWR、policy-gradient RL、推理期 guidance 与蒸馏的边界见[视频后训练与对齐专章](generative-models/video-post-training-alignment.md)；在线生成的暴露偏移、缓存、commit 和 SLO 见[因果、流式与实时专章](generative-models/causal-streaming-generation.md)。

</details>

**章节接口：** 本章维护五轴定义与组合约束。表示/骨干、分解/递推和目标/生成过程分别进入“生成原理”子组；后训练进入训练阶段，长视频与流式进入时间跨度与运行方式，推理扩展与加速进入预算和执行成本。导航是按问题查阅的入口，同一方法可以跨轴。

## 1. 方法分类总览

![视频生成五轴结构图：Representation、Factorization、Objective、Backbone 和 Deployment 五个交叉分类维度汇入 Configured Video Generator，再由系统的具体能力主张决定应报告画质、NFE、首帧延迟、deadline、漂移或控制证据；下方以 NOVA、Pyramidal Flow、CausVid 和 StreamDiffusionV2 说明受兼容约束的多轴组合。](../assets/diagrams/video-generation-five-axis-map.png)

**图 1：系统不是单标签，主张也不能脱离证据。** 图中示例只说明组合关系，不代表性能排序。五轴分别描述生成变量、数据分解、学习目标、网络实现与部署规格；它们不是必须依次执行的处理步骤。系统声称什么，就需要提供对应的质量、NFE、首帧延迟、deadline、长期漂移或闭环控制证据。

## 2. 五个分类维度

理解一个视频生成系统时，可以先分别回答下面五个问题，再把答案组合成完整配置。下表给出每个轴的定义、典型取值，以及它与其他轴的关系；后文将逐轴展开。

| 分类轴 | 核心问题 | 典型取值 | 与其他轴的关系 |
|---|---|---|---|
| **表示（Representation）** | 模型在哪种变量空间工作？ | RGB pixel、连续 AE/VAE latent、离散 VQ token、多尺度/混合状态 | 确定生成变量；生成顺序、训练目标和部署方式由其他轴补充 |
| **分解（Factorization）** | 数据联合分布按什么条件顺序产生或补全？ | full-sequence joint、stepwise state、strict AR、masked/block、hierarchical、causal chunk | 描述数据依赖；每个条件分布可以采用不同训练目标 |
| **目标（Objective）** | 参数通过什么统计信号学习？ | MLE/ELBO、adversarial、denoising/score、FM/RF、consistency/shortcut、DMD、preference/RL | 描述学习信号；网络实现和数据生成顺序由其他轴说明 |
| **骨干（Backbone）** | 用什么网络实现条件映射、score 或速度场？ | 2D/3D U-Net、DiT、decoder Transformer、RNN/recurrent-state/SSM、dense/sparse/linear mixer、FFN/MoE | 负责具体计算，可承载多种表示、分解方式和训练目标 |
| **部署（Deployment）** | 输出何时可见，系统受什么运行约束？ | offline multistep、few-step、preview、streaming、interactive、quantized/cached/pipelined | 描述运行规格，需要结合因果范围、采样步数和系统实测理解 |

VAE 在这套框架中常承担两种不同角色：一是用 ELBO 学习整个生成分布的潜变量模型；二是在现代视频系统中作为负责紧凑编码与解码的 tokenizer。后一种系统的上层 generator 可以使用 diffusion、flow、AR 或 DMD。若没有定义有限精度并生成可解码的实际 bitstream，仅凭 latent shape 只能说明表示预算，不能说明实际码率压缩；概率模型和熵编码是可选的压缩路径。因此，“使用 VAE”通常描述表示轴的一部分；完整系统还需要结合其余四轴理解 [[1]](#ref-1)。两种角色分别见[变分生成](generative-models/variational-generation.md)与[视频 Tokenizer](generative-models/video-tokenizers.md)。

### 2.1 三种常见系统配置

![三条视频 token 生成路线。A：像素视频经 causal 3D VAE 形成连续 latent grid，在 joint 或 frame/chunk 分解下由 diffusion/flow head 生成并解码；B：像素视频经 VQ、LFQ 或 BSQ 形成离散 token IDs，在 strict token 或 grouped AR 下用 categorical cross-entropy 预测并解码；C：部分 masked token set 经双向预测、置信度选择、提交高置信 token 和重掩码循环直至完成。页脚强调 representation、factorization、training head 与 deployment claim 不是同一概念。](../assets/diagrams/video-token-generation-routes.png)

**图 2：三种常见配置如何落在五个分类轴上。** A 路线把 codec 的重建上限、外层数据分解和内层去噪进度分开；B 路线把词表与 token 数量连接到序列长度、缓存和串行深度；C 路线展示 masked/discrete-diffusion 的并行 refinement。现代系统可以把 frame/chunk AR 放在外层，再在组内运行 diffusion、flow 或 masked head；即使得到少步内循环，也仍要另外实测 TTFF、deadline 和长期漂移。图的语义规范、被拒绝首稿与灰度验收见[生成记录](../sources/research_20260830_token_generation_schematic.md)。

图示流程说明：连续路线是 `pixel → causal 3D VAE → continuous latent → joint 或 frame/chunk factorization → diffusion/flow head → decode`；离散自回归路线是 `pixel → VQ/LFQ/BSQ → token IDs → strict 或 grouped AR → categorical CE → decode`；masked 路线从部分 mask 开始，经双向预测、置信度选择和提交，再把不确定位置 remask，循环到完整。这三种配置用于展示五个轴怎样组合；具体系统仍需分别说明表示、分解、训练 head 与部署证据。

<a id="3-representation"></a>

## 3. 视频表示

### 3.1 Pixel space

直接生成 RGB 能避免 codec 丢失，但视频张量随帧数、分辨率和通道数增长。像素空间可以搭配 GAN、AR、diffusion 或 flow；“pixel”只描述变量，不描述 loss。

像素模型的优势是重建上限不受外部 decoder 限制；代价是生成器必须同时承担低频结构、运动和高频纹理，训练与采样成本很高。比较 pixel 与 latent 模型时，必须把 codec 重建误差和 generator 误差分开。

### 3.2 Continuous latent

连续 AE/VAE 将视频

```math
x\in\mathbb{R}^{T\times H\times W\times C}
```

编码成

```math
z=E(x)\in
\mathbb{R}^{T'\times H'\times W'\times C_z},
\qquad
\hat{x}=D(z).
```

表示预算应分别报告时间、空间和通道：

```math
r_t=\frac{T}{T'},\qquad
r_s=\frac{HW}{H'W'},\qquad
r_{\mathrm{elem}}=\frac{THWC}{T'H'W'C_z}.
```

只写“$8\times$ VAE”可能把空间网格比、总元素比和 bitrate 混为一谈。没有可解码的实际 bitstream 时，只能报告 shape、dtype、网格或元素预算，不能报告实测 bpp/bitrate；固定精度码流也可以测量码率，并不一定需要熵模型。tokenizer 验收至少要包含文字、小物体、快速运动、闪烁、首尾 causal 边界和长段落漂移；完整四个计算维度与生成式 decoder 的幻觉边界见[视频 Tokenizer 专章](generative-models/video-tokenizers.md)。生成器分数再高，也不能可靠恢复 tokenizer 已系统性删除的信息。

### 3.3 Discrete token

VQ 类 tokenizer 将 encoder 输出映射到有限 codebook，生成器可使用 categorical likelihood、masked prediction、discrete diffusion 或其他目标。VQ-VAE 建立了神经离散表示，MAGVIT-v2 进一步展示视频 tokenizer 对语言模型式视觉生成的重要性 [[3]](#ref-3) [[6]](#ref-6)。

离散 token 的 codebook size、时空压缩、利用率、dead codes 和 reconstruction quality 共同决定上限。token 数少会降低序列成本，却可能让快速运动或细粒度对象不可恢复；token 数多则把压力转回上下文长度。

### 3.4 Spacetime patch 不等于离散 token

Sora 报告在压缩 latent 上切 spacetime patches，再由 Transformer diffusion 建模 [[18]](#ref-18)。Patchification 是把连续张量组织成 Transformer 输入单元；除非前置 tokenizer 真的量化到有限 codebook，否则不能写成“离散视觉 token”。

同理，**causal VAE**只表示 tokenizer 在时间上不偷看未来，便于在线编码或解码；它不证明上层生成器 causal，更不证明端到端 streaming。首帧、padding、chunk 与 cache 的详细规格见[视频 Tokenizer 专章](generative-models/video-tokenizers.md)。

<a id="4-factorization"></a>

## 4. 联合分布分解

为避免符号冲突，本章用 $k$ 表示**视频帧时间**，用 $\tau$ 表示**加噪或流匹配的时间变量**。

### 4.1 Full-sequence joint / bidirectional

模型一次对整段 latent $z_{1:K}$ 建模，空间和时间 token 可以双向交互。Video Diffusion Models、Lumiere 和许多 DiT 系统属于这一大类的不同实现 [[16]](#ref-16) [[17]](#ref-17)。

优点是能共同修订开头和结尾，短片段内一致性强；缺点是必须预先知道窗口，显存随时空 token 增长，而且完整窗口结束前通常无法稳定发出不可撤回的帧。

### 4.2 Recurrent 与 strict autoregressive

窄义自回归写成：

```math
p(x_{1:K}\mid c)
=
\prod_{k=1}^{K}
p(x_k\mid x_{<k},c).
```

$x_k$ 可以是像素、离散 token、连续 latent、帧或 chunk。每个条件分布也不必使用 categorical CE；它可以由 diffusion 或 flow head 表示。VideoPoet 展示 decoder-only multimodal token AR，MAR/NOVA 则说明连续 token 与 diffusion loss 也能进入广义 AR 系统 [[7]](#ref-7) [[8]](#ref-8) [[21]](#ref-21)。

严格 AR 天然支持变长输出，但存在串行深度、exposure bias 和长期误差累积。KV cache 减少重复计算，不消除每个 commit 单元依赖前缀的下界。

### 4.3 Masked / block iterative

Masked generation 每轮并行预测一组未知变量，再按置信度或 schedule 提交、重 mask。若第 $j$ 轮提交集合 $X_j$，可写成：

```math
p(X_{1:J}\mid c)
=
\prod_{j=1}^{J}
p(X_j\mid X_{<j},c),
```

但 $X_j$ 内部通常并行，attention 也可能双向。因此它与逐 token causal AR 在窄义上不同。MaskGIT 将 masked iterative decoding 与 raster AR 对照；MAR 又把 next-set prediction 称为广义 masked autoregression。教材必须声明采用哪一种定义 [[5]](#ref-5) [[8]](#ref-8)。

### 4.4 Hierarchical / next-scale

系统可以先生成低分辨率、关键帧、粗时间层或场景布局，再生成高分辨率与中间时间层。此处“autoregressive”可能发生在尺度而非视频时间。Pyramidal Flow 同时使用时间金字塔、flow matching 与单一 DiT，正说明 factorization 和 objective 可以交叉组合 [[20]](#ref-20)。

### 4.5 Causal chunk / rolling

每个新帧或 chunk 只能看过去；chunk 内部仍可双向联合生成。有限 lookahead 也可以形成流式系统，但必须把可读未来范围、revision window 和最终 commit frontier 写清，不能把它标成严格 causal。这里讨论的是 **data-time information constraint**，不是 noise-time sampler，也不是结构因果模型。

CausVid、Self Forcing 与 Separable Causal Diffusion 分别从蒸馏、自生成历史和“时间推理与迭代去噪解耦”推进这一分支 [[23]](#ref-23) [[24]](#ref-24) [[26]](#ref-26)。这些论文中的 causal 首先表示不访问未来帧，不能自动升级为干预正确或物理因果理解。

实现时还要把四层规格拆开：causal codec → causal generator → streaming commit → real-time SLO；任一层成立都不自动推出下一层。首帧与 chunk codec 细节见[视频 Tokenizer](generative-models/video-tokenizers.md)，commit、backpressure、open-horizon 与反证实验见[因果流式专章](generative-models/causal-streaming-generation.md)。

<a id="5-objective"></a>

## 5. 训练目标

### 5.1 Likelihood、ELBO 与 stochastic latent

VAE 最大化 evidence lower bound：

```math
\log p_\theta(x)
\ge
\mathbb{E}_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
-
D_{\mathrm{KL}}
\left(q_\phi(z\mid x)\Vert p(z)\right).
```

用于未知未来时，信息规格变成 $q_\phi(z\mid h,y,c)$ 在训练可见真实未来 $y$，而部署 $p_\psi(z\mid h,c)$ 只能见历史与合法条件；固定 prior 是后者的特例。若测试仍使用 posterior，结果只能算 oracle，不能代表部署生成。

它显式平衡重建与 latent prior，但会面对 posterior collapse、近似/摊销误差、prior–posterior gap 和时间 latent 未被利用。SVG-LP 用 history-conditioned learned prior 建模多模态未来，是 stochastic video prediction 的重要里程碑 [[1]](#ref-1) [[4]](#ref-4)。之后的路线分别增加 deep/clockwork hierarchy、fully latent residual dynamics、object/module structure 与 categorical RSSM；到 2026 又出现对象粒子 + latent action 的显式变分 world-model 接口。完整的 2015–2026 谱系、best-of-K 反例与潜变量对照实验见[变分生成专章](generative-models/variational-generation.md)。

### 5.2 Adversarial objective

GAN 通过判别器比较真实与生成分布 [[32]](#ref-32)：

```math
\min_G\max_D
\mathbb{E}_{x\sim p_{data}}\log D(x)
+
\mathbb{E}_{z\sim p(z)}
\log(1-D(G(z))).
```

视频判别器可看单帧、短片段或完整时空体。MoCoGAN 的内容/运动 latent 解耦属于表示设计，但它的训练 objective 是 adversarial；不能把它当成 VAE 的代表 [[2]](#ref-2)。

GAN 擅长锐利感知质量，却可能 mode collapse、训练不稳。到 diffusion 时代，adversarial loss 没有消失，而是常作为 decoder、蒸馏或 DMD2 的辅助信号。

### 5.3 Denoising、score 与 diffusion

DDPM 学离散反向条件分布；连续 score-SDE 则用同一 score 定义随机 reverse SDE 和共享边缘分布的确定性 probability-flow ODE [[9]](#ref-9) [[10]](#ref-10)。因此：

- ODE 不等于 flow matching；
- $\epsilon$、$x_0$、score 和常见 $v$ prediction 是给定 schedule 下可换算的参数化，不是四个互斥家族；
- DDIM、DPM-Solver 等首先属于 sampler，不是重新训练 objective [[31]](#ref-31) [[30]](#ref-30)。

### 5.4 Flow Matching 与 Rectified Flow

Flow Matching 回归选定概率路径的速度场；Rectified Flow 采用更具体的直线条件 coupling 与 rectification/reflow 思路 [[11]](#ref-11) [[12]](#ref-12)。直线训练插值不意味着近似网络产生的每条 ODE trajectory 都严格直，也不意味着模型天然一步。

### 5.5 Consistency、Shortcut 与 DMD

Consistency 让同一 PF-ODE 轨迹上的点映射到共同端点，可蒸馏，也可 standalone training；Shortcut 让网络额外条件于目标步长，支持不同推理预算 [[13]](#ref-13) [[28]](#ref-28)。

DMD 的核心是 distribution matching：用 target score 与 fake/student score 的差推动 student 分布靠近教师；该匹配项不要求逐步复制教师轨迹，但原始 DMD 还包含教师生成配对的回归项。DMD2 又加入 two-time-scale 更新、GAN loss，以及训练时模拟推理输入的 on-policy multi-step 机制 [[14]](#ref-14) [[15]](#ref-15)。所以 DMD 不是 consistency loss 的别名；这两篇的通用目标定义来自图像实验，视频运动、长时身份和速度收益必须由视频系统另证。

2025 的 sCM 继续解决连续时间 consistency 的稳定与扩展，正式摘要报告两步生成；2026 的 rCM 面向大规模图像/视频教师蒸馏，报告 1–4 步。两者的作者协议结果都不等于所有内容、时长和硬件下无损 [[29]](#ref-29) [[25]](#ref-25)。

### 5.6 Preference、reward 与 RL

偏好优化可以作用于已有 diffusion/flow generator，用人评、VLM、程序约束或 task reward 改变输出分布。它属于后训练 objective；不能从“用了 RL/DPO”推出 foundation objective 已改变，也不能用训练 reward 直接兼任最终裁判。

这一行标签仍不够描述完整系统：SFT 改变条件遵循的初始化，reward model 把人评或程序信号压缩为训练信号，DPO/RWR 使用离线或在线偏好，policy-gradient 方法还要处理采样轨迹和信用分配，推理期 reward guidance 则不更新基础模型。Consistency/DMD 主要改变采样映射或学生分布，也不能因为和 reward 同训就自动归为“对齐”。完整的目标、数据、反馈时点、reference policy、训练成本、reward hacking 与独立验收规格见[视频后训练与对齐专章](generative-models/video-post-training-alignment.md)。

<a id="6-backbone"></a>

## 6. 骨干网络

| Backbone | 典型用法 | 优点 | 主要边界 |
|---|---|---|---|
| 2D/3D U-Net | pixel/latent diffusion、局部时空卷积 | 多尺度局部结构强，成熟稳定 | 大窗口注意力与长程状态成本高 |
| 图像 backbone + temporal blocks | 从 T2I 权重迁移到视频 | 复用强图像先验 | temporal adapter 可能只学局部平滑 |
| DiT / spacetime Transformer | diffusion、FM、RF、consistency | 扩展参数和混合时空 token 灵活 | **global dense attention** 随 token 数二次增长；其他 topology 另有表达与 kernel 代价 |
| Decoder-only Transformer | 离散/连续 token AR、多模态统一 | 变长序列与统一接口 | 严格串行深度和 tokenizer 上限 |
| Recurrent / SSM | causal chunk、压缩状态 | 内存可控、适合持续输出 | 状态遗忘、暴露偏移、难以回改过去 |
| FFN/MoE 与 hybrid mixer | 模态、噪声阶段或 token 的容量分工 | total/active parameters 可分；选择性保留昂贵交互 | 路由轴必须写清；不是所有“expert”都有稀疏路由 |

“DiT 模型”“Transformer diffusion”“flow Transformer”不是同一层标签。DiT 只说明 backbone；它可以承载 denoising、score、FM、RF、consistency 或其他目标。更重要的是，Video DiT 也不是单一实现：full、factorized、window、sparse、linear、recurrent 与 hybrid mixer 的连边、复杂度和验证要求不同；完整 token 账、融合、位置、MoE、并行、缓存及骨干结构对照实验/固定检查点执行对照实验见[专章](generative-models/video-dit-backbones.md)。

<a id="7-deployment"></a>

## 7. 部署方式

| 声明 | 最低操作定义 | 必须报告 | 不能偷换成 |
|---|---|---|---|
| Few-step | 单个输出所需 NFE 明显减少 | NFE、solver、guidance、时长、分辨率、质量/覆盖曲线 | streaming 或长期稳定 |
| Causal | 新输出不读取声明范围外的未来数据 token；若有 finite lookahead 必须单列 | receptive field、块内访问、codec/generator 边界、训练/推理历史、未来扰动测试 | 结构因果理解或 streaming commit |
| Streaming | 完整序列结束前持续提交可播放输出；输出通常不可撤回，或只允许协议明确规定的有界修订 | commit 单元/hash、lookahead、revision、overlap/crop、条件生效点，以及适用的 backpressure、状态或 cache 策略 | “能生成长视频”或 real-time |
| Interactive | 生成期间可接收新 prompt/action 并在声明预算内生效 | 输入到可见响应延迟、状态保持、反事实控制 | 预先给定整条轨迹 |
| Real-time | 在指定硬件、精度、到达负载和播放时钟下持续满足端到端 deadline | cold/warm TTFF、condition-to-display、p50/p95/p99、miss、jitter、steady-state FPS、并发、soak 与恢复 | 单次平均 FPS |

StreamDiffusionV2 把 TTFF、逐帧 deadline、jitter、SLO-aware batching 和多 GPU pipeline 纳入正式系统评测；论文在 4×H100 的特定设置中报告首帧不超过约 0.5 秒等结果，这些数字不能脱离硬件、模型、分辨率、NFE 和精度外推 [[27]](#ref-27)。

开放时长也必须拆成固定长片、测试长度外推、启动时未知终点和恒定资源架构四层。程序能继续调用 sampler，只证明没有主动停止；只有 quality–time/survival curve、resident/外存斜率、EOS/reset 语义和失败样本，才能判断内容与系统是否真的支持 open horizon。完整方法谱系、五道证据门与长时域稳定性实验见[长视频生成专章](generative-models/long-video-generation.md)。

## 8. 视频时间与生成迭代

最常见的概念错误，是把视频帧时间 $k$ 与去噪或流匹配时间 $\tau$ 混成一个 $t$。二者回答不同问题：

| 时钟 | 描述什么 | 例子 |
|---|---|---|
| 视频时间 $k$ | 内容中的帧、latent slice 或时间块 | 画面从第 1 帧推进到第 2 帧 |
| 加噪或流匹配的时间变量 $\tau$ | 生成状态在扰动或运输路径上的位置 | 对同一帧、块或整段视频执行多次采样更新 |

整段联合 diffusion 可以在一次更新中处理所有视频位置，不需要先完成第 $k$ 帧再处理第 $k+1$ 帧；帧或块自回归模型则可能在每个外层单元内部运行一条去噪链，再按其提交规则推进。纯分类式条件头不需要这条噪声时间链。无论采用哪种结构，采样步数、实际网络调用次数和已交付帧数都应分别报告。

<a id="9-20232026"></a>

## 9. 代表方法

| 时间 / 工作 | 五轴配置摘要 | 真正推进 | 证据边界 |
|---|---|---|---|
| 2023 首次公开 → ICLR 2024 MAGVIT-v2 [[6]](#ref-6) | discrete video token × masked/LM factorization × Transformer | tokenizer 成为语言模型式视觉生成的关键变量 | tokenizer/图像比较不能替代开放视频生成评测 |
| 2023 首次公开 → ICML 2024 VideoPoet [[7]](#ref-7) | discrete multimodal token × decoder-only AR | 一个 AR 模型统一多种视频输入输出 | 序列长度、tokenizer 和串行成本仍在 |
| 2024 MAR [[8]](#ref-8) | continuous token × next-set AR × diffusion loss | 证明 AR 不要求 VQ 与 CE | 主要是图像证据，不能直接外推视频运动 |
| 2024 Sora report [[18]](#ref-18) | compressed latent × spacetime patch × Transformer diffusion | 统一时长、分辨率和宽高比的 patch 表示 | 技术报告未公开全部架构、参数、sampler 和成本 |
| 2024 Diffusion Forcing [[19]](#ref-19) | sequence factorization × per-token noise | 将 diffusion 与 causal sequence learning 连接 | 不等于商品级视频生成或实时部署 |
| 2025 Pyramidal Flow [[20]](#ref-20) | latent × temporal-pyramid AR × FM × DiT | 一模型跨时间/空间尺度生成 | 作者协议内效率，不证明 FM 天生少步 |
| 2025 NOVA [[21]](#ref-21) | continuous latent × frame/set AR × token diffusion | AR、连续表示和 diffusion objective 明确交叉 | 需要分别报告帧间与帧内串行深度 |
| 2025 MAGI [[22]](#ref-22) | frame-causal × within-frame masked | 分开帧间 causal 与帧内并行生成 | masked AR 命名依论文定义，不等于 strict token AR |
| 2025 CausVid [[23]](#ref-23) | causal student × video DMD × few-step streaming | 从双向教师到因果少步 student | 教师偏差、mode coverage 和长期漂移仍需测 |
| 2025 Self Forcing [[24]](#ref-24) | causal AR × self-rollout training × rolling KV | 直接处理 teacher-forcing exposure gap | “real-time”依具体配置；不证明闭环世界模型 |
| 2026 rCM [[25]](#ref-25) | large video teacher × continuous-time consistency × 1–4 step | 把 consistency 扩展到大规模视频教师 | 作者设置内 15–50× 等数字不可普遍外推 |
| 2026 SCD [[26]](#ref-26) | causal temporal encoder × frame-wise diffusion decoder | 把一次性时间推理与逐步去噪计算解耦 | causal 仍是时间箭头，不是物理因果 |
| 2026 StreamDiffusionV2 [[27]](#ref-27) | generator × cache/scheduler/pipeline × SLO | 从模型 NFE 推进到 TTFF、jitter、deadline 系统证据 | 依赖多 GPU、模型、精度、负载和工程栈 |

三年的主线不是“Diffusion 被 Flow 替代”：

1. **2024：表示与分解解耦。** 连续 token 可以 AR，离散 token 也可 masked；spacetime patch 不等于 VQ。
2. **2025：objective 与数据时间交叉。** Flow 可配时间金字塔，diffusion loss 可作为 AR 条件头，DMD 可蒸馏 causal student。
3. **2026：few-step 与部署证据分开。** 目标函数继续稳定化，系统论文开始报告 TTFF、deadline、jitter 和多 GPU pipeline。

## 10. 模型分类示例

按以下顺序读论文，不要从标题猜家族：

1. **生成变量是什么？** 找 encoder、quantizer、latent shape、compression 和 decoder。
2. **数据怎样分解？** 找 attention mask、commit 单元、帧/chunk 顺序、mask schedule 和层级。
3. **训练目标是什么？** 找完整 loss，而不是只看“velocity”“one-step”或“autoregressive”。
4. **采样器是什么？** 找 NFE、solver、guidance、随机性和是否需要 teacher。
5. **网络实现是什么？** U-Net、DiT、decoder Transformer、recurrent/SSM 只是实现层。
6. **部署主张是什么？** 对照是否真的报告 TTFF、p95 deadline、jitter、缓存、峰值显存和交互响应。
7. **证据对应哪个 claim？** 画质、人类偏好、长时状态、物理、控制与 SLO 不能互相替代。

一个最小 model card 可以写成：

~~~yaml
representation:
  variable: continuous_video_latent
  codec: causal_vae
  temporal_compression:
  spatial_compression:
factorization:
  data_time: causal_chunk
  commit_unit:
  within_chunk_attention:
objective:
  foundation:
  post_training:
  teacher_dependency:
sampler:
  algorithm:
  nfe:
  stochastic:
backbone:
  family:
  latent_grid_and_patch:
  mixer_and_mask:
  position_and_condition_fusion:
  total_and_active_parameters:
execution:
  dtype_quantization:
  cache_and_parallelism:
  flops_vram_latency_communication:
deployment:
  mode: offline | few_step | streaming | interactive
  hardware_and_precision:
  ttff_p50_p95:
  frame_deadline_and_miss_rate:
evidence:
  quality_and_coverage:
  drift_and_state:
  control_or_task:
  known_limitations:
~~~

## 11. 常见问题

- **“AR 就是离散 VQ + 交叉熵。”** AR 是条件分解；变量和条件分布都可以连续。
- **“Masked 与 AR 永远互斥。”** 窄义 strict token AR 不同于 masked iterative；广义 next-set 文献会把后者称为 masked AR，必须声明定义。
- **“预测 velocity 就是 Rectified Flow。”** Diffusion 的 $v$ parameterization、FM vector field 和 RF velocity 都使用速度语言。
- **“用了 ODE 就是 Flow Matching。”** Score diffusion 本身有 PF-ODE，DPM-Solver 也积分 diffusion ODE。
- **“Flow Matching 天然一步。”** FM 的训练可 simulation-free，采样通常仍需积分；少步取决于路径、误差和 solver。
- **“Consistency 就是单步教师蒸馏。”** CM 可 standalone training，也常用多步 refinement。
- **“DMD 是 Consistency 的别名。”** 前者重点匹配分布，后者重点约束同一轨迹映射。
- **“少步就等于流式实时。”** Few-step 只减少单个输出的 NFE；TTFF、frame deadline、缓存、长时漂移另测。
- **“Causal attention 证明理解因果。”** 它只限制信息流向，不证明干预、反事实或物理规律。
- **“DiT 是新的概率模型家族。”** DiT 是 backbone，可承载多个 objective。
- **“VAE 分数高，最终视频就不会坏。”** codec 只给上限；generator、sampler、conditioning 和后处理仍会失败。
- **“最新论文的作者速度就是平台能力。”** 速度必须绑定硬件、模型大小、精度、分辨率、时长、NFE、并发和统计口径。

## 12. 专题索引

| 页面 | 负责回答 | 不应承担 |
|---|---|---|
| 本总览 | 五轴 taxonomy、跨轴组合、历史与选型 | 每个 SDE/ODE 的完整推导 |
| [递归预测](generative-models/recurrent-prediction.md) | 逐步状态、teacher forcing、rollout | 把所有递归模型归成 objective |
| [变分生成](generative-models/variational-generation.md) | future-aware posterior、history-only prior、ELBO/collapse、层级/对象 latent、多未来 proper score | 把现代 codec、diffusion noise、确定性 latent 或 posterior oracle 等同完整 stochastic future generator |
| [视频 Tokenizer 与生成式压缩](generative-models/video-tokenizers.md) | 表示接口、连续/离散/混合 latent、压缩指标、causal codec、重建与下游生成 | 把 latent shape 当实际码率；替代上层 factorization/objective 章节 |
| [对抗生成](generative-models/adversarial-generation.md) | 时空判别器、mode collapse、现代辅助角色 | 把 GAN 与 content/motion representation 混写 |
| [自回归生成](generative-models/autoregressive-generation.md) | strict frame/token/chunk factorization、continuous head | 把 AR 限定为 VQ+CE |
| [掩码生成](generative-models/masked-generation.md) | mask schedule、block commit、双向上下文 | 假定 masked 只能离散 |
| [扩散模型](generative-models/diffusion-models.md) | DDPM→score→SDE/PF-ODE、参数化、sampler | 重复完整 streaming 系统 |
| [Flow 与 Consistency](generative-models/flow-consistency-models.md) | FM/RF/CM/Shortcut/DMD 与 few-step 证据 | 把 causal/streaming 当 objective |
| [Video DiT 与骨干扩展](generative-models/video-dit-backbones.md) | token 预算、attention topology、position/fusion、MoE、parallelism/cache 与公平比较 | 重复 tokenizer/objective 推导；把多卡或少步误称骨干复杂度下降 |
| [压缩与推理加速综述导航](generative-models/inference-acceleration.md) | 从 NFE、单次前向、bit/访存、复用、kernel 和并行分析端到端成本，并链接至六篇独立综述 | 把 FLOPs、kernel、DiT-only、E2E 或多卡倍数混报；相乘不同论文倍数 |
| [Test-Time Scaling](generative-models/test-time-scaling.md) | 多候选、轨迹搜索、验证器、临时适配、自适应预算与质量—成本曲线 | 把精选最好样例、oracle、更多 NFE 或同 reward 自证写成基础模型能力提升 |
| [长视频生成](generative-models/long-video-generation.md) | fixed-long、length extrapolation、open-horizon、整段/分层/滑窗/滚动路线、长期状态与资源曲线 | 把可继续采样、精选最长演示、流式或多镜头自动写成长期稳定 |
| [因果、流式与实时](generative-models/causal-streaming-generation.md) | codec→generator→commit→SLO 规格、自生成历史、KV/cache、lookahead、backpressure 与恢复 | 把低 NFE、因果 mask 或长 demo 自动写成实时；重复长视频方法总览 |

推荐先读本章，再按 representation 进入[视频 Tokenizer](generative-models/video-tokenizers.md)，按 objective 进入变分、Diffusion 或 Flow/Consistency，按 backbone 进入[Video DiT 与骨干扩展](generative-models/video-dit-backbones.md)；分析实际部署问题时，先进入[压缩与推理加速综述导航](generative-models/inference-acceleration.md)，再按瓶颈选择蒸馏、量化、剪枝、稀疏、缓存或系统专题；随后根据 factorization 去读 AR、masked 或 causal streaming。最后回到[大模型系统路线](foundation-models.md)、[评测指南](evaluation.md)和[World Models](world-models.md)，检查能力 claim 是否真的由对应证据支持。

## 参考文献

<a id="ref-1"></a>[1] [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114). Diederik P. Kingma and Max Welling. ICLR. 2014.

<a id="ref-2"></a>[2] [MoCoGAN: Decomposing Motion and Content for Video Generation](https://openaccess.thecvf.com/content_cvpr_2018/html/Tulyakov_MoCoGAN_Decomposing_Motion_CVPR_2018_paper.html). Tulyakov et al. CVPR. 2018.

<a id="ref-3"></a>[3] [Neural Discrete Representation Learning](https://proceedings.neurips.cc/paper/2017/hash/7a98af17e63a0ac09ce2e96d03992fbc-Abstract.html). van den Oord, Vinyals and Kavukcuoglu. NeurIPS. 2017.

<a id="ref-4"></a>[4] [Stochastic Video Generation with a Learned Prior](https://proceedings.mlr.press/v80/denton18a.html). Denton and Fergus. ICML. 2018.

<a id="ref-5"></a>[5] [MaskGIT: Masked Generative Image Transformer](https://openaccess.thecvf.com/content/CVPR2022/html/Chang_MaskGIT_Masked_Generative_Image_Transformer_CVPR_2022_paper.html). Chang et al. CVPR. 2022.

<a id="ref-6"></a>[6] [Language Model Beats Diffusion — Tokenizer is Key to Visual Generation](https://proceedings.iclr.cc/paper_files/paper/2024/hash/036912a83bdbb1fd792baf6532f102d8-Abstract-Conference.html). Yu et al. ICLR. 2024.

<a id="ref-7"></a>[7] [VideoPoet: A Large Language Model for Zero-Shot Video Generation](https://proceedings.mlr.press/v235/kondratyuk24a.html). Kondratyuk et al. ICML. 2024.

<a id="ref-8"></a>[8] [Autoregressive Image Generation without Vector Quantization](https://proceedings.neurips.cc/paper_files/paper/2024/hash/66e226469f20625aaebddbe47f0ca997-Abstract-Conference.html). Li et al. NeurIPS. 2024.

<a id="ref-9"></a>[9] [Denoising Diffusion Probabilistic Models](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html). Ho, Jain and Abbeel. NeurIPS. 2020.

<a id="ref-10"></a>[10] [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456). Song et al. ICLR Oral. 2021.

<a id="ref-11"></a>[11] [Flow Matching for Generative Modeling](https://openreview.net/forum?id=PqvMRDCJT9t). Lipman et al. ICLR. 2023.

<a id="ref-12"></a>[12] [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://openreview.net/forum?id=XVjTT1nw5z). Liu, Gong and Liu. ICLR. 2023.

<a id="ref-13"></a>[13] [Consistency Models](https://proceedings.mlr.press/v202/song23a.html). Song et al. ICML. 2023.

<a id="ref-14"></a>[14] [One-step Diffusion with Distribution Matching Distillation](https://openaccess.thecvf.com/content/CVPR2024/html/Yin_One-step_Diffusion_with_Distribution_Matching_Distillation_CVPR_2024_paper.html). Yin et al. CVPR. 2024.

<a id="ref-15"></a>[15] [Improved Distribution Matching Distillation for Fast Image Synthesis](https://proceedings.neurips.cc/paper_files/paper/2024/hash/54dcf25318f9de5a7a01f0a4125c541e-Abstract-Conference.html). Yin et al. NeurIPS. 2024.

<a id="ref-16"></a>[16] [Video Diffusion Models](https://proceedings.neurips.cc/paper/2022/hash/39235c56aef13fb05a6adc95eb9d8d66-Abstract-Conference.html). Ho et al. NeurIPS. 2022.

<a id="ref-17"></a>[17] [Lumiere: A Space-Time Diffusion Model for Video Generation](https://doi.org/10.1145/3680528.3687614). Bar-Tal et al. SIGGRAPH Asia. 2024.

<a id="ref-18"></a>[18] [Video Generation Models as World Simulators](https://openai.com/index/video-generation-models-as-world-simulators/). OpenAI. Technical report. 2024.

<a id="ref-19"></a>[19] [Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2aee1c4159e48407d68fe16ae8e6e49e-Abstract-Conference.html). Chen et al. NeurIPS. 2024.

<a id="ref-20"></a>[20] [Pyramidal Flow Matching for Efficient Video Generative Modeling](https://proceedings.iclr.cc/paper_files/paper/2025/hash/3ab228c4703c4459b1a600ebadc5732c-Abstract-Conference.html). Jin et al. ICLR. 2025.

<a id="ref-21"></a>[21] [Autoregressive Video Generation without Vector Quantization](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6e5112eaa45f8c30b242c5f576213a92-Abstract-Conference.html). Deng et al. ICLR. 2025.

<a id="ref-22"></a>[22] [Taming Teacher Forcing for Masked Autoregressive Video Generation](https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_Taming_Teacher_Forcing_for_Masked_Autoregressive_Video_Generation_CVPR_2025_paper.html). Zhou et al. CVPR. 2025.

<a id="ref-23"></a>[23] [From Slow Bidirectional to Fast Autoregressive Video Diffusion Models](https://openaccess.thecvf.com/content/CVPR2025/html/Yin_From_Slow_Bidirectional_to_Fast_Autoregressive_Video_Diffusion_Models_CVPR_2025_paper.html). Yin et al. CVPR. 2025.

<a id="ref-24"></a>[24] [Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4823f831af67a3ef15e41a85434422a-Abstract-Conference.html). Huang et al. NeurIPS. 2025.

<a id="ref-25"></a>[25] [Large Scale Diffusion Distillation via Score-Regularized Continuous-Time Consistency](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0534abc9e6db91683d82186ef0d68202-Abstract-Conference.html). ICLR. 2026.

<a id="ref-26"></a>[26] [Causality in Video Diffusers is Separable from Denoising](https://openaccess.thecvf.com/content/CVPR2026/html/Bai_Causality_in_Video_Diffusers_is_Separable_from_Denoising_CVPR_2026_paper.html). Bai et al. CVPR. 2026.

<a id="ref-27"></a>[27] [StreamDiffusionV2: A Streaming System for Dynamic and Interactive Video Generation](https://proceedings.mlsys.org/paper_files/paper/2026/hash/698cfaf72a208aef2e78bcac55b74328-Abstract-Conference.html). MLSys. 2026.

<a id="ref-28"></a>[28] [One Step Diffusion via Shortcut Models](https://proceedings.iclr.cc/paper_files/paper/2025/hash/559a0998fab1d19b80e7e43a5852401c-Abstract-Conference.html). ICLR. 2025.

<a id="ref-29"></a>[29] [Simplifying, Stabilizing and Scaling Continuous-time Consistency Models](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7e9c2053258b1bdd32ff2654802cd594-Abstract-Conference.html). ICLR. 2025.

<a id="ref-30"></a>[30] [DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps](https://proceedings.neurips.cc/paper_files/paper/2022/hash/260a14acce2a89dad36adc8eefe7c59e-Abstract-Conference.html). Lu et al. NeurIPS. 2022.

<a id="ref-31"></a>[31] [Denoising Diffusion Implicit Models](https://openreview.net/forum?id=St1giarCHLP). Song, Meng and Ermon. ICLR. 2021.

<a id="ref-32"></a>[32] [Generative Adversarial Nets](https://proceedings.neurips.cc/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html). Goodfellow et al. NeurIPS. 2014.
