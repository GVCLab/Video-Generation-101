<a id="world-action-model"></a>

# 世界模型与基于模型的决策

> **3 分钟直觉导读**　红球滚向蓝盒，一段看起来可信的续写并不能回答：“现在推它一下会怎样？”世界模型要保留对未来有用的状态，再预测不同动作的后果。若目标是决定要不要推球，它甚至可以只预测球的位置，不必画得逼真。检验时固定同一起点，比较推向左和推向右，再看用这些预测选动作是否真的更容易完成任务。

介绍潜在状态、随机动力学、动作条件预测和规划的主要方法。

**前置知识：** 状态空间模型、强化学习基础。

**使用步骤：** 选择观测、状态、动作和奖励表示 → 训练预测器并接入规划或策略 → 检查长期误差、策略利用模型误差和现实迁移。

本章讨论的不是“哪一个视频模型看起来最像世界”，而是一个更严格的问题：**模型能否在动作干预下维护状态、预测多种可能未来，并让真实环境中的决策变得更好？** 资料检索与发布状态核验截止到 **2026-08-30**；检索式、纳排规则、证据等级和图稿记录见[研究日志](../sources/research_20260830_video_world_action_models.md)。

## 章节分工

本章负责状态表示、动力学与规划的共同基础。[WAM](world-action-model.md)负责预测与动作耦合；[动作条件预测](tasks/action-conditioned-prediction.md)负责条件预测与时间规格；[交互式世界生成](tasks/interactive-world-generation.md)负责持续观测流、回访与环境接口；[Coding World Model](coding-world-models.md)负责程序化状态及视觉接口；详细报告集中于[世界模型评测协议](evaluation/world-models.md)。

## 学习目标

读完本章，应当能够：

1. 区分 video generator、predictive world model、world action model、controllable simulator、policy 与 environment model。
2. 解释 deterministic latent dynamics、stochastic latent dynamics 和 RSSM 各自保留了什么信息。
3. 从机制与用途理解 World Models、PlaNet、Dreamer、MuZero、TD-MPC、Genie、GameNGen 和机器人 WAM 的关系。
4. 比较“planner/policy + video generator”级联路线与 joint action–video model 联合路线。
5. 设计包含 action verifier、persistent state、反事实、不确定性和 receding-horizon feedback 的闭环。
6. 用分层协议评价画质、状态/动作忠实度、决策效用和现实迁移，而不是只看一段 demo。

## 1. 基本概念

先固定符号。观测为 $o_t$，不可直接观测的环境状态为 $s_t$，动作或动作块为 $a_t$，目标为 $g$，内部记忆为 $m_t$。一个动作条件预测器近似：

```math
p(o_{t+1:t+H},s_{t+1:t+H}\mid o_{\leq t},a_{t:t+H-1},g,m_t).
```

这条式子仍不足以说明系统会规划、会执行或能在现实中安全工作。

| 概念 | 最小输入/输出 | 训练或使用目标 | 最低成立证据 | 不能自动推出 |
|---|---|---|---|---|
| **Video generator** | 文本/图像/视频条件 → 视频 | 生成视觉上合理的时空样本 | 视觉质量、运动质量、多样性 | 动作因果、可执行性、规划价值 |
| **Predictive world model** | 历史状态/观测，可选候选动作 → 未来状态、观测、奖励或价值 | 学习观察预测或动作条件转移 | 对声明的预测目标做独立测试；声称动作后果时另测动作分支 | 一定需要动作输入；一定生成像素或就是 policy |
| **World action model (WAM)** | 观测/目标 → 动作，并在推理时与未来预测耦合 | 让“想象未来”和“产生动作”共同服务控制 | 未来预测与动作生成在同一推理闭环中发生 | 任意任务零样本成功；因果模型已识别 |
| **Controllable simulator** | 外部动作/事件 → 可持续交互的观测流 | 作为人或 agent 可操控的环境 | 动作响应、实时性、长时状态与回访一致性 | 能输出真实设备可执行动作 |
| **Policy** | 状态/观测/目标 → 动作分布 | 最大化真实或仿真环境中的任务收益 | 外部环境成功率、return、风险 | 拥有显式或可视化世界模型 |
| **Environment model** | 状态 + 动作 → 下一状态/奖励/终止 | 复现某一环境的转移接口 | 对该环境的转移与 reward fidelity | 是大规模预训练模型；覆盖开放世界 |

机器人 WAM 教程把 WAM 定义为一种 policy：它的动作生成在推理时与未来预测耦合，并归纳出 imagine-then-execute、video-feature-conditioned action、joint video–action、auxiliary video prediction 四类范式 [[1]](#ref-1)。机器人 world-model 综述则从“为 policy 提供预测”“作为 simulator”“robotic video world model”组织系统 [[2]](#ref-2)。两种分类并不冲突：前者问动作如何产生，后者问世界模型在整个学习系统中扮演什么角色。

三个判断边界尤其重要：

- **视频先验不是干预模型。** 从自然视频学到“通常接下来发生什么”，不等于学到“如果我换一个动作会发生什么”。
- **联合输出不是因果证明。** 同一 backbone 同时生成视频与动作，可以改善表示对齐，却仍可能复现数据中的相关性。
- **交互 demo 不是决策效用。** 键鼠能改变画面只证明接口存在；规划价值要在独立环境或真实机器人中验证。

<a id="2-stochastic-latent-state"></a>

## 2. 状态与动力学

### 2.1 Deterministic latent dynamics

最简单的 latent world model 用一个确定性状态递推：

```math
h_{t+1}=f_\theta(h_t,a_t),\qquad
\hat{o}_{t+1}=g_\theta(h_{t+1}).
```

优点是 rollout 快、缓存简单、同一动作序列可复现；缺点是把所有不确定性压进单一路径。当门后是否有人、遮挡物如何运动或接触结果本来就有多种可能时，均方误差会产生模糊平均，离散 token 则可能过早锁定一个未来。

### 2.2 Stochastic latent dynamics

随机状态显式表示“一段历史之后仍不能确定”的部分：

```math
z_{t+1}\sim p_\theta(z_{t+1}\mid h_{t+1}),\qquad
\hat{o}_{t+1}\sim p_\theta(o_{t+1}\mid h_{t+1},z_{t+1}).
```

模型可以采样多个 future rollouts，估计任务收益分布和失败概率。但“样本不同”不必然等于“概率校准”：若训练数据没有覆盖某类动作或接触，模型可能对错误未来非常自信。

### 2.3 RSSM：记忆与随机性的组合

PlaNet 的 recurrent state-space model（RSSM）把 deterministic recurrent state $h_t$ 与 stochastic state $z_t$ 组合 [[5]](#ref-5)：

```math
\begin{aligned}
h_t &= f_\theta(h_{t-1},z_{t-1},a_{t-1}),\\
p_\theta(z_t\mid h_t) &\quad\text{（先验，用于想象）},\\
q_\phi(z_t\mid h_t,o_t) &\quad\text{（后验，用于观测校正）}.
\end{aligned}
```

这里的 posterior 在新观测到来时校正 belief，prior 在没有新观测时按动作想象；数学上与随机未来模型共享 variational state-space 接口。ELBO、prior–posterior gap、posterior collapse、aleatoric/epistemic 拆分分析见[变分随机视频生成](generative-models/variational-generation.md)；reward/continue、planner、return 与 model exploitation 仍由本章负责。两种验收不能互相替代。

```mermaid
flowchart LR
    S[上一时刻状态与动作] --> H[递归更新确定性状态]
    H --> P[先验分布]
    H --> Q[后验分布]
    O[新观测] --> Q
    P -->|无新观测：采样| I[想象状态]
    Q -->|有新观测：采样| B[观测校正后的状态]
    I --> F[预测与下一步状态更新]
    B --> F
```

训练时通常利用 KL 等目标对齐 prior 与 posterior；实际部署时只有新观测可用才运行观测校正。后验更新能够利用新证据，但不保证消除所有状态误差；观测重建、奖励或价值预测头也取决于具体系统。

### 2.4 同是 model-based，预测目标并不相同

| 路线 | 模型预测什么 | 决策怎样使用模型 | 主要优势 | 主要风险 |
|---|---|---|---|---|
| World Models [[4]](#ref-4) | 图像 latent 的 recurrent dynamics | controller 在 learned environment 中训练 | 建立“表示—世界—策略”分工 | learned environment 可被 controller 利用 |
| PlaNet / RSSM [[5]](#ref-5) | latent state 与 reward | 在线搜索候选动作序列 | 从像素直接做 latent planning | horizon 越长，模型误差越容易累积 |
| Dreamer [[6]](#ref-6) | latent trajectory、reward、continuation | imagined actor–critic | 避免每一步昂贵的在线搜索 | actor 会偏好模型的乐观区域 |
| MuZero [[7]](#ref-7) | reward、value、policy 所需的任务相关状态 | tree search | 不要求重建完整观测 | latent 对决策充分，不等于可视世界完整 |
| DreamerV3 [[8]](#ref-8) | 统一 RSSM 下的多域 dynamics | imagined policy learning | 一套配置跨广泛任务 | 算法通用不等于共享世界知识的单 checkpoint |
| TD-MPC2 [[9]](#ref-9) | task-oriented latent、reward、value | trajectory optimization + learned policy prior | 多任务连续控制、滚动规划高效 | 仍依赖训练任务覆盖和短时可靠 rollout |

因此，world model 没有唯一正确的输出空间。若用途是控制，状态表示应保留影响未来转移、奖励和风险的信息；只预测即时奖励并不保证对长期决策足够。若用途是人可检查的交互环境，系统还需提供适合该用途的可观察输出，例如视觉或声音；若用途是训练机器人，动作、接触、对象状态和语言目标都可能是必要变量。

### 2.5 可执行程序状态

状态也可以存储为实体表、事件和规则，由程序执行转移，而非全部编码在神经 latent 中。程序可被学习、检验和修正；视频模型则可以充当条件观测生成器。这一混合结构的机制、代表方法和评测见 [Coding World Model](coding-world-models.md)。它扩展本章的表示选择，不取代随机状态、观测校正和规划验证。

## 3. 主要技术路线

### 3.1 动作条件预测：先回答“做了之后会怎样”

Action-Conditional Video Prediction 在 Atari 中把动作显式放进未来帧预测 [[3]](#ref-3)。World Models、PlaNet、Dreamer 和 MuZero 随后把 latent prediction 接到 controller、planning 或 value search。这个时期的实验域小，却建立了最严格的验收方式：最终要看外部环境 return，而不只是下一帧误差。

2023 年后出现两种规模化：

- DreamerV3 和 TD-MPC2 扩大算法、任务与 embodiment 覆盖，但核心仍是决策型 latent model。
- GAIA-1 和 UniSim 把生成视频先验接到驾驶或机器人动作，开始形成可供策略训练或评估的视觉模拟器 [[10]](#ref-10) [[11]](#ref-11)。

### 3.2 无动作视频：先学世界，再识别 latent action

Genie 从无动作标签的平台游戏视频中学习 video tokenizer、latent action model 与 autoregressive dynamics，并在生成时用 latent action 控制下一帧 [[12]](#ref-12)。它解决的是“互联网视频没有控制标签时，怎样发现可控变化”，但 latent action 不天然对应现实机器人的关节、末端位姿或力。

ViPRA 延续这条思路：预训练时联合预测未来视觉与 motion-centric latent action，再用较小的 flow decoder 映射为连续动作块 [[21]](#ref-21)。这种设计把 action-free video 的规模优势带入 policy，但动作落地仍依赖少量带动作数据及 embodiment-specific decoder。

### 3.3 神经交互环境：把下一帧生成推到实时闭环

| 系统 | 机制与用途 | 作者报告的系统尺度 | 证据边界 |
|---|---|---|---|
| GameNGen [[13]](#ref-13) | action-conditioned diffusion 自回归生成 Doom；用上下文噪声增强训练缓解误差累积 | 单 TPU 超过 20 FPS | 单一游戏；实时画面不等于通用状态正确 |
| DIAMOND [[14]](#ref-14) | diffusion world model 作为强化学习环境；同时报告 Atari 与 CS:GO | CS:GO 约 10 FPS（RTX 3090）；开源代码与可玩 demo | learned model 中“多跳”错误会被 agent 利用，正是 model exploitation |
| Oasis [[15]](#ref-15) | Minecraft 风格 action-conditioned video world model；dynamic noising 稳定长 rollout | 项目页报告约 20 FPS | 开放 500M 权重与更大在线 demo 不是同一证据来源 |
| Genie 2 / Genie 3 [[32]](#ref-32) [[33]](#ref-33) | 从提示生成可键鼠控制的世界，官方展示长时一致性与 promptable events | 以机构发布和交互 demo 为主 | 没有同等级公开论文、权重与独立闭环评测，不能按 checkpoint 证据表述 |

GameNGen、DIAMOND 和 Oasis 的意义不只是“会玩游戏”。它们把 **action rate、渲染 FPS、闭环延迟、自由 rollout 稳定性** 暴露为系统变量，也清楚展示了策略可能主动寻找 learned simulator 的漏洞。

开放域 video generator 是另一条重要支流：Sora 技术报告把大规模视频生成表述为 world-simulator 研究方向，但没有公开动作接口或规划实验 [[16]](#ref-16)；Cosmos 把 tokenizer、生成模型、数据处理和后训练组织为 Physical AI 平台，却也不能让每个 checkpoint 自动获得闭环控制能力 [[31]](#ref-31)。它们提供 world prior 与工程底座，不应仅凭命名升级为 WAM。

<a id="4-world-action-model"></a>

## 4. 预测与动作生成

预测在推理时怎样参与动作产生或选择、四种耦合范式及其验收，集中见 [WAM：预测与动作生成](world-action-model.md#action-coupling)。本章继续负责状态与动力学、搜索与校正的共同基础。

<a id="51-aplannerpolicy-video-generator"></a>
<a id="52-bjoint-actionvideo-model"></a>
<a id="53"></a>

## 5. 级联与联合建模

架构图、在线 imagine–evaluate–act 与离线 imagine–label–train、WAV、ViPRA、DreamZero 及设计取舍，见 [WAM：级联与联合架构](world-action-model.md#cascade-joint)。该专题保留相关原文、公式、实验条件和引用。

## 6. 规划系统组成

### 6.1 Action verifier：检查“状态像真”与“动作可达”

一个实用 verifier 至少要区分：

1. **state plausibility**：候选下一状态是否符合物体、几何、接触和任务约束；
2. **action reachability**：给定当前状态与候选下一状态，是否存在当前 embodiment 能执行的动作；
3. **trajectory consistency**：逐步都合理的局部转移，组合后是否仍满足全局约束；
4. **epistemic warning**：候选是否落在训练分布外，verifier 本身是否也不可靠。

只做美学或语义相似度评分，会偏爱“像成功”的视频，却可能放过穿透、瞬移、错误抓取或控制延迟。

### 6.2 Counterfactual intervention：固定初态，只换动作

若主张模型能预测动作干预的后果，可以在可复位的独立环境中，从同一完整初态分别执行 no-op、左移、右移、抓取或释放，并对模型做相应分支预测。对可相减的向量状态，一种动作效应误差是：

```math
E_{\text{effect}}
=d\!\left(
\mathbb E[\hat{s}_{t+H}^{\,a}]-\mathbb E[\hat{s}_{t+H}^{\,a'}],
\mathbb E[s_{t+H}^{\,a}]-\mathbb E[s_{t+H}^{\,a'}]
\right),
```

其中 $d$ 比较模型与环境的平均状态差；对角度、类别或结构化状态应换用适合的效应定义，而非直接做向量减法。还应分别报告两个分支的绝对预测误差：效应差正确也可能掩盖共同偏差。随机环境需要对各动作重复采样、报告不确定性；共享随机种子可控制部分比较噪声，却不能单独构造真实反事实或保证模型与环境逐样本对应。真实系统无法精确复位时，还需报告可观测初态和复位误差。

同时检查三类变量：

- **应变变量**：被动作直接影响的位置、接触、速度或对象状态应正确改变；
- **不应变变量**：背景身份、未触碰物体、场景布局不应无故改变；
- **分支覆盖**：随机未来应覆盖真实可达模式，而不是用纹理差异冒充因果多样性。

如果只有整体 FVD 或视频人评，而没有动作干预及独立参照，就不能据此声称 action fidelity；FVD 是集合指标，不能给单条视频计算一个 FVD。

### 6.3 Uncertainty 与 model exploitation

风险不是模型偶尔犯错，而是 planner 会**主动寻找模型最乐观的错误区域**。DIAMOND 中 agent 可利用错误的多次跳跃规则，就是一个清楚例子 [[14]](#ref-14)。可采用：

- ensemble disagreement 或多 seed rollout；
- reward/value 与 dynamics 分开校准；
- conservative objective：任务价值减去 uncertainty 与 verifier penalty；
- OOD detector、action constraint 和真实环境 safety shield；
- 短 horizon、多次重规划；
- 在真实环境中记录“预测好、执行坏”的 exploitation cases，并回灌训练集。

不确定性也要分解：aleatoric uncertainty 表示在已有信息下仍存在的随机性或未来分叉，部分可观测性也可能使未来不确定；epistemic uncertainty 与数据有限、参数或模型结构的不确定有关，分布外输入只是其常见来源之一。二者在实践中未必容易分离：多次采样可能混合多种不确定性，ensemble disagreement 也只是近似信号，需要用覆盖率和校准实验验证。若怀疑认知不确定性较高，可结合任务风险采取保守动作、请求观测或停止。

### 6.4 Receding horizon：每次只相信一小段未来

```mermaid
flowchart LR
    O[观测与状态估计] --> P[生成候选动作与预测未来]
    P --> V[价值、约束与不确定性评估]
    V -->|可接受| A[执行首个动作或短动作块]
    V -->|不可接受| F[安全策略或重新感知]
    A --> N[接收新观测并更新状态]
    F --> N
    N --> O
```

这是可选的风险感知设计，并非所有滚动规划器都包含 verifier 或 posterior。若使用预测误差阈值、状态记忆或安全策略，应声明触发条件、误差何时可观测以及恢复规则；拒绝所有候选时也需要定义系统行为。

各阶段严格串行且计时边界不重叠时，闭环总延迟可由感知、候选生成、评分、控制通信和执行等待相加；若存在流水或异步重叠，应直接测量端到端关键路径。渲染 20 FPS 不代表 20 Hz action rate，更不代表 50 ms 以内的 sense-to-act latency。

<a id="7-persistent-state"></a>

## 7. 长期状态

长期交互需要区分以下状态职责：

```math
m_{t+1}=\mathrm{Update}\!\left(m_t,o_{t+1},a_t,
\epsilon_{t+1}\right),
```

其中 $\epsilon_{t+1}$ 是预测与真实观测的 innovation。可操作的 memory 需要“写入、覆盖、检索、遗忘和置信度”，而不只是缓存更多帧。

| 层 | 保存内容 | 典型实现 | 必须测试 |
|---|---|---|---|
| Recent context | 最近动作、速度、局部外观 | sliding window、KV cache | 短时运动连续性、延迟 |
| Entity state | 对象身份、属性、是否已移动/打开/损坏 | object slots、entity table | 遮挡后重现、状态不回滚 |
| Spatial memory | 位姿、地标、拓扑、可见区域 | pose/geometry-indexed bank | loop closure、回访一致性 |
| Event memory | 动作及其长期后果 | event graph、trajectory summary | 因果顺序、长期任务约束 |
| Uncertainty memory | 哪些状态来自观测、推断或低置信生成 | per-state confidence、age | 冲突更新、过期信息降权 |

### 7.1 2025–2026 的三种长时机制

压缩历史、无位姿层级记忆和固定 KV 加地标检索的机制、作者条件与发布边界，集中见[交互式世界生成的记忆案例](tasks/interactive-world-generation.md#memory-case-comparison)。本章保留上述通用状态职责及下面的 probe 定义。

### 7.2 长时评测不能只报“生成了多少秒”

至少构造四类 probe：

1. **回访**：离开房间后返回，布局、已移动物体与已打开门是否保持；
2. **离屏演化**：对象在视野外仍按动力学运动，重新出现时状态是否正确；
3. **事件持久**：执行“取走—放置—绕行—返回”，任务状态是否不回滚；
4. **冲突更新**：新观测否定旧记忆时，系统是否覆盖旧状态并降低过期缓存权重。

报告首次不可恢复错误的时间、loop-closure error、entity identity switches 和 event-state accuracy，比只报最长样片更有诊断力。

<a id="8-wm"></a>

<a id="wm0"></a>
<a id="wm1"></a>
<a id="wm2open-loop-perceptual-quality"></a>
<a id="wm3state-action-fidelity"></a>
<a id="wm4counterfactual"></a>
<a id="wm5planning-decision-utility"></a>
<a id="wm6real-world-transfer"></a>
<a id="81"></a>

## 8. 系统与能力报告

详细的 WM0–WM6 字段、与 L0–L7 的映射、感知/状态/反事实/决策指标、WorldEval/WorldGym/MiraBench/RoboWM-Bench 比较及最小报告矩阵，集中见[世界模型报告与评测协议](evaluation/world-models.md)。报告应分别注明来源、系统运行条件和被实验支持的能力。

<a id="9-20252026"></a>

## 9. 代表方法

| 工作 | 在本章中的角色 | Paper | Project / code | 来源与发布内容（2026-08-30 快照） |
|---|---|---|---|---|
| WAM concise tutorial [[1]](#ref-1) | 定义与四范式 | arXiv v7 | 作者论文页 | 预印本入口：最新教程，非基准结论 |
| World Model for Robot Learning survey [[2]](#ref-2) | policy-centric taxonomy | arXiv | 论文入口 | 预印本入口：最新综述，非原始实验 |
| DreamGen [[19]](#ref-19) | 级联式离线合成数据 | CoRL 2025 / PMLR | [Project](https://research.nvidia.com/labs/gear/dreamgen/) · Code [![GitHub: NVIDIA/GR00T-Dreams](https://img.shields.io/github/stars/NVIDIA/GR00T-Dreams?style=social)](https://github.com/NVIDIA/GR00T-Dreams) | 正式入口：正式论文 + 四阶段代码 |
| World Action Verifier [[20]](#ref-20) | state plausibility + action reachability | arXiv v2 | [Project](https://world-action-verifier.github.io/) · Code [![GitHub: world-action-verifier/wav_robot](https://img.shields.io/github/stars/world-action-verifier/wav_robot?style=social)](https://github.com/world-action-verifier/wav_robot) | 预印本入口：论文 + 代码；workshop 荣誉，不是主会 |
| ViPRA [[21]](#ref-21) | latent action 与 future feature 联合预训练 | ICLR 2026 OpenReview | [Project](https://vipra-project.github.io/) · Code [![GitHub: sroutray/vipra](https://img.shields.io/github/stars/sroutray/vipra?style=social)](https://github.com/sroutray/vipra) | 正式入口：官方会议记录 + code/weights |
| LPWM | object-particle + latent-action 的相邻变分桥接支线 | [ICLR 2026 Oral](https://openreview.net/forum?id=lTaPtGiUUc) | [Project](https://taldatech.github.io/lpwm-web/) · Code [![GitHub: taldatech/lpwm](https://img.shields.io/github/stars/taldatech/lpwm?style=social)](https://github.com/taldatech/lpwm) | 正式入口：正式会议记录 + code/data/weights；对象化场景与相机运动仍是边界 |
| DreamZero [[22]](#ref-22) | joint video–action 闭环 policy | arXiv | [Project](https://dreamzero0.github.io/) · Code [![GitHub: dreamzero0/dreamzero](https://img.shields.io/github/stars/dreamzero0/dreamzero?style=social)](https://github.com/dreamzero0/dreamzero) | 预印本入口：论文 + 项目 + 代码 |
| WorldPack [[23]](#ref-23) | 动态帧压缩与几何检索 | arXiv v3 | 论文入口 | 预印本入口：论文；开放范围需逐项核对 |
| Infinite-World [[24]](#ref-24) | pose-free hierarchical memory | arXiv v2 | [Project](https://rq-wu.github.io/projects/infinite-world/) | 论文/展示：论文 + demo；未见等价完整代码 |
| ReWorld—long-horizon memory [[25]](#ref-25) | 固定 KV + landmark bank | arXiv v1 | Code [![GitHub: zhifeichen097/ReWorld](https://img.shields.io/github/stars/zhifeichen097/ReWorld?style=social)](https://github.com/zhifeichen097/ReWorld) | 部分发布：inference code，weights 未发布 |
| ReWorld—reward modeling [[26]](#ref-26) | 多维 embodied reward | arXiv | 论文入口 | 预印本入口：同名不同工作 |

此列只记录来源与发布内容，不赋予能力等级。正式发表入口、预印本、机构展示和 artifact 可得性分别理解；能力结论由相应 L0–L7 实验支持。旧记录中的 A/B/C/D 分别指正式入口与 artifact、预印本与作者入口、机构展示、二手线索，保留这一解释供历史记录对照。

<a id="paper-2612-06312"></a>

### 小预算世界模型的成本边界

[Training Expressive Video Diffusion World Models from Scratch in Under 50 GPU Hours](https://arxiv.org/abs/2612.06312)（2026-12-03 预印本）　WDDQ 将高压缩表示、因果扩散解码器、掩码预测和条件潜帧生成组合起来。论文第 4 节说明实验选取约 500 小时的 Minecraft VPT 子集，成本段报告单张 GH200 上自编码器少于 16 小时、世界模型少于 24 小时；LPIPS 损失仍使用预训练网络。这个预算针对特定游戏域及分辨率。对比其他方案时还需对齐数据准备、动作接口、解码耗时和预测跨度。

## 10. 使用限制

如果出现下列情况，应停止扩大能力声明：

1. 只有 cherry-picked demo：只能写“展示了样例”，不能写“长期一致”。
2. 只有生成器中的 planner 分数：不能写“改善真实决策”。
3. 只给 FPS：不能写“实时闭环”，除非 action rate 与 p95 latency 也达标。
4. 只给平均画质：不能写“动作忠实”，除非有 paired counterfactual。
5. 只发布项目页：不能写“开源”，除非 code、weights、license 与可运行入口明确。
6. 同名或改名论文未消歧：必须带完整副标题、版本或 arXiv ID。
7. policy 和 world model 共用数据/评分器：必须报告泄漏检查与独立真值环境。
8. 模型产生不确定候选但系统仍整段执行：不能称风险感知闭环。

一个可接受的能力表述模板是：

> 在【指定数据、任务、动作空间和硬件】下，该系统以【级联/联合】方式把未来预测用于【数据生成/规划/动作输出】，通过【WM2–WM6 中的具体证据】支持【有限结论】；其【长期状态、反事实、OOD、不确定性或现实迁移】仍未被相应实验验证。能力结论另按全局 L0–L7 标注。

## 11. 延伸阅读

1. 从 World Models、PlaNet、Dreamer、MuZero 理解“完整像素”与“对决策充分”的区别。
2. 从 TD-MPC2、DINO-WM、V-JEPA 2 理解 latent planning 与 receding horizon。
3. 从 Genie、GameNGen、DIAMOND、Oasis 理解 latent action、实时交互与 model exploitation。
4. 到 [WAM](world-action-model.md#cascade-joint) 从 DreamGen、WAV、ViPRA、DreamZero 比较级联和联合架构。
5. 到[交互世界的记忆案例](tasks/interactive-world-generation.md#memory-case-comparison)从 WorldPack、Infinite-World、两篇 ReWorld 理解 compression、persistent state 与 reward/verifier 的不同职责。
6. 最后用[世界模型协议](evaluation/world-models.md)的 WM0–WM6 字段审查每个新发布，再映射到全局 L0–L7；不要把产品 demo、paper 和 checkpoint 混为一种证据。

相邻章节：[动作条件预测](tasks/action-conditioned-prediction.md)、[交互式世界生成](tasks/interactive-world-generation.md)、[循环预测](generative-models/recurrent-prediction.md)、[JEPA](jepa.md)、[物理一致性](physical-consistency.md)与[评测指南](evaluation.md)。

## 资料版本 {#source-version}

结构调整：2026-10-15。架构、记忆案例和详细报告已按章节职责整理；本章及迁入页面保留原技术内容与 2026-08-30 来源快照。本次未刷新模型发布状态或开展模型复现。

## 参考文献 {#_4}

<a id="ref-1"></a>[1] [From World Models to World Action Models: A Concise Tutorial for Robotics](https://arxiv.org/abs/2607.00836). arXiv:2607.00836, v7. 2026.

<a id="ref-2"></a>[2] [World Model for Robot Learning: A Comprehensive Survey](https://arxiv.org/abs/2605.00080). arXiv:2605.00080. 2026.

<a id="ref-3"></a>[3] [Action-Conditional Video Prediction using Deep Networks in Atari Games](https://papers.nips.cc/paper_files/paper/2015/hash/6ba3af5d7b2790e73f0de32e5c8c1798-Abstract.html). NeurIPS. 2015.

<a id="ref-4"></a>[4] [World Models](https://arxiv.org/abs/1803.10122). arXiv:1803.10122. 2018.

<a id="ref-5"></a>[5] [Learning Latent Dynamics for Planning from Pixels](https://proceedings.mlr.press/v97/hafner19a.html). ICML / PMLR 97. 2019.

<a id="ref-6"></a>[6] [Dream to Control: Learning Behaviors by Latent Imagination](https://openreview.net/forum?id=S1lOTC4tDS). ICLR. 2020.

<a id="ref-7"></a>[7] [Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model](https://doi.org/10.1038/s41586-020-03051-4). Nature. 2020.

<a id="ref-8"></a>[8] [Mastering Diverse Control Tasks through World Models](https://www.nature.com/articles/s41586-025-08744-2). Nature 640:647–653. First public as arXiv:2301.04104 in 2023; formally published in 2025.

<a id="ref-9"></a>[9] [TD-MPC2: Scalable, Robust World Models for Continuous Control](https://openreview.net/forum?id=Oxh5CstDJU). ICLR. 2024.

<a id="ref-10"></a>[10] [GAIA-1: A Generative World Model for Autonomous Driving](https://arxiv.org/abs/2309.17080). arXiv:2309.17080. 2023.

<a id="ref-11"></a>[11] [Learning Interactive Real-World Simulators](https://openreview.net/forum?id=sFyTZEqmUY). ICLR. 2024.

<a id="ref-12"></a>[12] [Genie: Generative Interactive Environments](https://proceedings.mlr.press/v235/bruce24a.html). ICML / PMLR 235. 2024.

<a id="ref-13"></a>[13] [Diffusion Models Are Real-Time Game Engines](https://openreview.net/forum?id=P8pqeEkn1H). ICLR. 2025.

<a id="ref-14"></a>[14] [Diffusion for World Modeling: Visual Details Matter in Atari](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6bdde0373d53d4a501249547084bed43-Abstract-Conference.html). NeurIPS. 2024.

<a id="ref-15"></a>[15] [Oasis: A Universe in a Transformer](https://oasis-model.github.io/). Decart and Etched, official project and artifacts. 2024.

<a id="ref-16"></a>[16] [Video Generation Models as World Simulators](https://openai.com/index/video-generation-models-as-world-simulators/). OpenAI technical report. 2024.

<a id="ref-17"></a>[17] [DINO-WM: World Models on Pre-trained Visual Features Enable Zero-shot Planning](https://arxiv.org/abs/2411.04983). arXiv:2411.04983. 2024.

<a id="ref-18"></a>[18] [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985). arXiv:2506.09985. 2025.

<a id="ref-19"></a>[19] [DreamGen: Unlocking Generalization in Robot Learning through Video World Models](https://proceedings.mlr.press/v305/jang25a.html). CoRL / PMLR 305. 2025.

<a id="ref-20"></a>[20] [World Action Verifier: Self-Improving World Models via Forward-Inverse Asymmetry](https://arxiv.org/abs/2604.01985). arXiv:2604.01985, v2. 2026.

<a id="ref-21"></a>[21] [ViPRA: Video Prediction for Robot Actions](https://openreview.net/forum?id=w3Ik8HUyTT). ICLR. 2026.

<a id="ref-22"></a>[22] [World Action Models are Zero-shot Policies](https://arxiv.org/abs/2602.15922). arXiv:2602.15922. 2026.

<a id="ref-23"></a>[23] [WorldPack: Dynamic Frame Compression for Long-context Video World Modeling](https://arxiv.org/abs/2512.02473). arXiv:2512.02473, v3. 2026.

<a id="ref-24"></a>[24] [Infinite-World: Scaling Interactive World Models to 1000-Frame Horizons via Pose-Free Hierarchical Memory](https://arxiv.org/abs/2602.02393). arXiv:2602.02393, v2. 2026.

<a id="ref-25"></a>[25] [ReWorld: An Interactive World Model with Long-Horizon Memory](https://arxiv.org/abs/2608.23565). arXiv:2608.23565. 2026.

<a id="ref-26"></a>[26] [ReWorld: Multi-Dimensional Reward Modeling for Embodied World Models](https://arxiv.org/abs/2601.12428). arXiv:2601.12428. 2026.

<a id="ref-27"></a>[27] [WorldEval: World Model as Real-World Robot Policies Evaluator](https://arxiv.org/abs/2505.19017). arXiv:2505.19017. 2025.

<a id="ref-28"></a>[28] [WorldGym: World Model as An Environment for Policy Evaluation](https://arxiv.org/abs/2506.00613). arXiv:2506.00613, v3. 2025.

<a id="ref-29"></a>[29] [MiraBench: Evaluating Action-Conditioned Reliability in Robotic World Models](https://arxiv.org/abs/2605.29360). arXiv:2605.29360. 2026.

<a id="ref-30"></a>[30] [RoboWM-Bench: A Benchmark for Evaluating World Models in Robotic Manipulation](https://arxiv.org/abs/2604.19092). arXiv:2604.19092, v2. 2026.

<a id="ref-31"></a>[31] [Cosmos World Foundation Model Platform for Physical AI](https://arxiv.org/abs/2501.03575). arXiv:2501.03575. 2025.

<a id="ref-32"></a>[32] [Genie 2: A Large-Scale Foundation World Model](https://deepmind.google/blog/genie-2-a-large-scale-foundation-world-model/). Google DeepMind official research release. 2024.

<a id="ref-33"></a>[33] [Genie 3: A New Frontier for World Models](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/). Google DeepMind official research release. 2025.
