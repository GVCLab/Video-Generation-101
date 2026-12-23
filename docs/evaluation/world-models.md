# 世界模型报告与评测协议

将来源、运行条件和行为证据分别记录，用于动作条件预测、可交互生成环境与 WAM 的比较。

**前置知识：** [评测总览](../evaluation.md)、[世界模型](../world-models.md)。

**使用步骤：** 固定声明与测试单位 → 记录来源和运行规格 → 选择相应 L0–L7 实验 → 在独立环境核查决策收益。

本页负责详细报告字段与指标。能力约定 L0–L7 的唯一释义见[评测总览](../evaluation.md#52)；WM 编号用于兼容已有报告，不构成另一套能力排名。场景特有的动作延迟和回访协议仍由[动作条件预测](../tasks/action-conditioned-prediction.md)与[交互式世界生成](../tasks/interactive-world-generation.md)负责。

## 1. 报告对象与能力证据

单个总分会掩盖“画面好但动作错”或“短时准但规划会利用漏洞”。发布内容、运行规格与行为能力分别报告；字段完整不等于能力通过。这里保留 **WM0–WM6** 作为世界模型报告字段编号，避免与[评测指南](../evaluation.md)中面向能力主张的全局 **L0–L7 报告约定**混淆：WM0–WM1 是发布与系统前提，不是能力等级；WM2–WM6 分别对应所需的全局能力证据。

| 报告字段（兼容 WM 编号） | 对应的能力证据 L0–L7 | 解释 |
|---|---|---|
| WM0 发布内容 | 不对应能力等级 | 只说明结论来自哪里、artifact 是否可得 |
| WM1 系统规格 | 不对应能力等级 | 只说明速度、延迟、动作频率与内存边界 |
| WM2 open-loop 感知 | L0–L2 | 从渲染质量到时间、语义与物理诊断 |
| WM3 状态与动作 | L3 | 给定动作后的状态转移是否正确 |
| WM4 反事实与不确定性 | L4 | 换动作时是否产生正确且校准的分支 |
| WM5 规划与决策 | L5–L6 | 先验证闭环 rollout，再验证策略排序与决策收益 |
| WM6 现实迁移 | L7 | 是否在独立真实系统中改善成功率、安全或数据效率 |

### WM0：发布内容与证据来源

对每一个结论记录：

- paper 版本、venue 状态、项目页更新日期；
- code、weights、data、evaluation script 是否公开；
- 论文 checkpoint 是否等同公开 checkpoint，公开小模型是否等同在线大 demo；
- 数字来自 peer-reviewed paper、arXiv、作者项目、代码 README 还是厂商发布。

### WM1：系统与运行规格

| 字段 | 统一报告方式 | 常见误读 |
|---|---|---|
| FPS | 生成帧数 / wall-clock second；注明硬件、batch、采样步数 | 把离线吞吐当交互速度 |
| 分辨率 | 模型实际输出，不把后处理上采样混入 | 分辨率更高就更物理 |
| Rollout horizon | 同时报 frames、seconds、decision steps 与首次失效点 | 只报最好样片长度 |
| Action rate | 每秒接受/执行多少次新 action；注明 action chunk | 与 video FPS 混为一谈 |
| Memory | context frames/tokens、KV 大小、landmark/entity store、增长率 | “支持长视频”等于有 persistent state |
| Latency | p50/p95 sense-to-act、first-frame、replan latency | 用平均 FPS 掩盖长尾卡顿 |

### WM2：open-loop perceptual quality

在 teacher-forced 或固定动作序列下报告 FVD/LPIPS/SSIM、human preference、temporal artifacts，并把 camera motion、对象运动、接触和遮挡分层。注明 teacher forcing 的真值输入频率与自由 rollout 的时长：前者使用真实观测作为部分或全部上下文，可抑制预测误差在上下文中的累积，不能直接代表自主生成的长期表现。FVD 比较样本集合；LPIPS/SSIM 比较样本对，在多种未来均合理时，单一参考的逐样本误差可能惩罚合理的另一种结果。此层主要回答生成结果的感知与时序表现；动作是否产生正确后果，还需要 WM3–WM4 的对照和参考。

### WM3：state 与 action fidelity

- 从生成视频提取对象 pose、速度、接触、关节状态和任务事件，与真值轨迹比较；
- 计算 action-conditioned transition error、action recognizability、inverse-dynamics consistency；
- 对 no-op、相反动作、无效动作和边界动作分别报告；
- 检查 visual action、proprioception 与真实控制命令是否时序对齐。

### WM4：counterfactual 与不确定性

- 在可保存和恢复状态的模拟器中，从同一完整状态运行多种动作，并以独立环境的分支结果为参考；真实系统若无法精确重置，应报告可观测初态、重置误差、随机化和重复次数，避免把相似观测视为完全相同的物理状态；
- 每个初态和动作使用多个种子，比较模型与参照的结果分布；固定或共享随机种子可减少部分比较噪声，但本身不能构造真实反事实，也不能保证不同系统的随机性一一对应；
- 按任务和模型输出选择 causal effect error、branch coverage、事件概率校准、negative log-likelihood 或 risk–coverage curve；NLL 需要可计算且可比较的概率密度或明确的近似方法，隐式视频生成器不能仅凭样本直接报告精确 NLL；
- 设计 OOD 动作组合、未见对象关系和接触条件；
- 对“高价值但高 uncertainty”的候选，验证 conservative scoring 是否降低灾难失败。

**Risk–coverage 的分母。** 对预先定义的 $N$ 个独立评测请求，令 $a_i=1$ 表示系统接受第 $i$ 个请求或候选，$\ell_i$ 为其在独立环境中的损失，则覆盖率为 $\sum_i a_i/N$，接受部分的风险为 $\sum_i a_i\ell_i/\sum_i a_i$。当全部拒绝时，覆盖率为零，接受风险没有定义，不能记作零风险。以失败指示为损失时，例如只接受 100 个请求中的 3 个且都成功，即使接受风险为零，也不能与接受 80 个请求的系统只按风险直接比较。应扫描在开发集确定的阈值，报告覆盖率、接受样本数、损失定义和不确定性；部署评价还需记录被拒绝请求的 fallback、等待或人工处理结果，不能把拒绝自动视为安全完成。若多个候选来自同一个请求，应先说明筛选与计数单位，避免重复计数。

**稀有危险事件不能只看准确率。** 例如 1,000 次请求中有 10 次真正危险，一律预测安全也有 99% 的准确率，却漏掉全部危险。另一检测器检出其中 9 次，但对其余 990 次安全请求误报 99 次：危险召回率为 90%，报警的精确率却只有 $9/(9+99)\approx8.3\%$。精确率依赖危险事件的基率；召回率是以危险事件为分母的条件比例，在危险样本构成和检测器表现固定时不因基率变化而自动变化，但跨场景的危险类型变化仍可能使其改变。应同时报告混淆矩阵、基率、阈值、漏报率、误报率、置信区间和被接受请求的实际风险。重复帧或同一 episode 内的连续报警不能自动当作独立事件，抽样和不确定性应以任务或 episode 等独立单位为准。

上述只接受 3 个请求且均成功的例子也不能据此证明风险接近零：若把三次看作同分布独立试验，零失败时单侧 95% 精确二项置信上限为 $1-0.05^{1/3}\approx63.2\%$。该计算依赖独立同分布和预先固定的接受规则；样本相关、阈值在测试集上选择或环境分布变化时，不能直接套用。要支持低风险声明，需要足够多有代表性的独立试验，并在目标覆盖率下报告不确定性。

### WM5：planning / decision utility

若主张规划或决策收益，应在独立于被测世界模型的环境中比较实际策略结果；该环境可以是模拟器或真实系统，需说明其可信范围和与训练环境的差异。模型内 rollout 可用于筛选候选，但不能单独证明外部决策收益：

- policy ranking correlation：模型中的 policy 排名与真实环境排名是否一致；
- planning regret：world-model planner 与 oracle/真实 rollout planner 的收益差；
- model exploitation gap：在模型内高分、真实环境低分的差距；
- data efficiency：加入世界模型或合成数据后，达到同一成功率需要多少真实样本；
- safety utility：碰撞、违规、失败恢复和 constraint violation 是否改善。

为了使 regret 可复现，可先规定独立环境中的期望回报 $J_{\mathrm{env}}(\pi)$ 与一个可执行参考策略 $\pi_{\mathrm{ref}}$，再报告 $J_{\mathrm{env}}(\pi_{\mathrm{ref}})-J_{\mathrm{env}}(\pi_{\mathrm{model}})$：正值表示被测策略相对参考存在回报差距。若参考只是有限计算预算下的搜索结果，应称“相对该参考的差距”，不应称全局最优 regret；由于参考也可能较弱，该差距可以为负。真实执行次数、初态、随机性、时间范围、奖励尺度及失败处理都应一致，并给出基于任务或 episode 的不确定性。

不确定性计算应匹配实验的独立采样单位：同一任务或初始场景下的多次 episode 可能相关，不能一律当作独立任务来扩大有效样本量。若两种策略在匹配的场景或种子上评测，应保留配对关系，直接估计回报差及其区间；若场景由多个任务组成，可按任务或场景聚类重采样，并说明任务数及抽样方式。只在一组固定任务上重复执行得到的区间，反映这些任务上的执行随机性，不能自动推广到新任务。

排名与绝对预测也要分开。例如真实成功率为 20%、40%、60%，模型预测为 60%、80%、100% 时，三项排序完全一致，但各项都高估 40 个百分点；高排名相关不能证明绝对成功概率已校准。反过来，即使整体排名良好，最优候选或高风险尾部仍可能排错。比较模型内与独立环境的回报差时，还需使用同一奖励定义和时间范围；若一侧采用 VLM 代理 reward，应先校准或单独报告，不能把两个不同分数的差额直接解释为 exploitation。

**策略选择和最终验证应分开。** 若在同一批环境试验中挑选成功率最高的候选，再用这批数据报告它的收益，结果可能因挑中了随机高分而偏乐观，尤其在候选很多、每个候选试验次数很少时。应固定候选生成与选择预算，在选择之后用独立初态或独立试验评估选中策略，同时报告所有候选的选择规则、测试次数和未完成试验。排名相关也受候选范围、真实回报估计噪声和并列处理影响；需要报告候选数量、逐策略试验数及不确定性，并另测 top-1 选中策略的真实收益或相对参考差距。独立环境若只是模拟器，所得收益仍限于该模拟器和所测任务分布。

WorldGym 把 action-conditioned video model 当作 policy evaluation environment，用 Monte Carlo rollouts 与视觉语言模型 reward 评估 VLA policy；作者报告模型内成功率与真机成功率高度相关，并能保留不同版本、规模和 checkpoint 的相对排序 [[28]](#ref-28)。论文同时明确指出真实物体交互仍难生成，因此“ranking 可用”与“绝对转移可信”仍是两个问题。

### WM6：real-world transfer

最后报告冻结/微调设置、真实机器人与相机、任务数、重复次数、成功率置信区间、干预次数、故障类别和 sim-to-real gap。若只在生成器自身 rollout 中评估 planner，不应记为通过 WM5，更不能据此支持全局 L7 的现实效用主张。

## 2. 评测集与最小报告矩阵

| 工作 | 主要补充 | 仍需搭配 |
|---|---|---|
| WorldEval [[27]](#ref-27) | 用 Policy2Vec 构造 latent-action world simulator，在线比较 policy 与 checkpoint 排名 | 独立环境的绝对成功率、广泛失败类别 |
| WorldGym [[28]](#ref-28) | 从真实初始帧做 Monte Carlo rollout，以 VLM reward 评估 policy 排名和新任务泛化 | 更可靠的物体交互、绝对校准和安全 |
| MiraBench [[29]](#ref-29) | physical adherence、action-following fidelity 与 optimism bias | 真实闭环 transfer |
| RoboWM-Bench [[30]](#ref-30) | 将生成的人手/机器人操作视频恢复为 embodied action，并在物理约束仿真中执行，暴露空间、接触与非物理形变错误 | 真机 transfer、更广任务、长期 memory 与成本报告 |

以下是面向完整交互与现实迁移主张的推荐矩阵，而非要求所有研究都覆盖每格。根据研究声明选择适用项，对未测试、不可用或不适用的格子明确标记；OOD 还需定义相对训练分布改变了什么：

| 层级 | 指标 | 短 horizon | 长 horizon | In-distribution | OOD |
|---|---|---:|---:|---:|---:|
| WM1 系统 | FPS、action Hz、p95 latency、memory | ✓ | ✓ | ✓ | ✓ |
| WM2 感知 | perceptual/temporal quality | ✓ | ✓ | ✓ | ✓ |
| WM3 状态动作 | pose/contact/event/action fidelity | ✓ | ✓ | ✓ | ✓ |
| WM4 反事实 | paired intervention、calibration | ✓ | ✓ | ✓ | ✓ |
| WM5 决策 | ranking、regret、exploitation gap | ✓ | ✓ | ✓ | ✓ |
| WM6 现实 | success、safety、transfer gap | ✓ | ✓ | ✓ | ✓ |


<a id="arrow-of-time"></a>

### 2.1 时间方向判断中的编码干扰

一段水杯跌落的视频，倒放时碎片会聚回杯子。若先压缩整段视频再把解码帧倒序，物理事件的方向和帧间编码留下的痕迹会一起反转。模型可能通过后者判断播放方向。[Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead](https://arxiv.org/abs/2612.17284)（时间箭头研究，§4–6，图 8–9） 用两组互补对照分离这两条线索。

| 对照 | 保留的线索 | 怎么做 | 结果怎样解释 |
|---|---|---|---|
| COCOCHAOS | 编码方向 | 100 段各 72 帧的序列，每段让 10 个 COCO 抠图物体随机做直线运动，分别正向和反向编码 | 缺乏明确物理方向时，预测仍随编码方向改变，说明模型利用了编码痕迹 |
| AoT Codec-Free | 事件方向 | 用手机连拍以每秒 10 张独立照片记录 100 个具有明确时间方向的片段，保留逐张图像 | 去掉帧间编码后再测正倒放，检查语义方向判断保留了多少 |

**如何读结果？** 在 COCOCHAOS 的 H.264、CRF 35 设置下，作者报告像素探针在正向编码和反向编码上的准确率分别为 98% 和 2%。同样的内容换了编码方向，结论几乎翻转。换用预测模型也要做这个检查。作者让 V-JEPA 2 根据上下文预测后续表征，以正放和倒放的预测误差差异度量预期违背，观察到结果同样受编码影响。

**复测建议。** 从同一组原始帧分别正向、倒向编码，解码后把两组排列回相同的事件顺序，再分别生成正放与倒放输入。按原始片段划分训练和测试，避免成对版本跨集合泄漏。逐项报告编码器、压缩强度、播放方向和误差差值的符号。独立连拍对照应直接读取图片序列，重新导出为帧间压缩视频会重新引入待排除的线索。

<a id="paper-2612-28941"></a>

### 回访时见不到目标，如何计分

[LotusTea-Bench: Benchmarking Interaction-Induced State Memory in Video World Models](https://arxiv.org/abs/2612.28941)（2026-12-17 预印本）　LotusTea-Bench 检查交互改变的状态在遮挡后能否恢复。先查目标是否可见、交互过程是否成立，再判断露出物体的数量与种类、外观及相对位置。阅读表 2 和附录逐项统计时要同时看进入第二阶段的样本数。建议报告总尝试数、通过门槛数和通过后的正确数，避免用少数成功露出的样本代表整组表现。

## 资料版本

结构调整：2026-10-15；正文由世界模型原报告章节迁入，原报告资料截至 2026-08-30。时间方向评测于 2026-12-14 核对预印本，其他基准、代码与权重状态沿用原记录；未运行模型。原始出处见[研究日志](../../sources/research_20260830_video_world_action_models.md)。

## 参考文献

<a id="ref-27"></a>[27] [WorldEval: World Model as Real-World Robot Policies Evaluator](https://arxiv.org/abs/2505.19017). arXiv:2505.19017. 2025.

<a id="ref-28"></a>[28] [WorldGym: World Model as An Environment for Policy Evaluation](https://arxiv.org/abs/2506.00613). arXiv:2506.00613, v3. 2025.

<a id="ref-29"></a>[29] [MiraBench: Evaluating Action-Conditioned Reliability in Robotic World Models](https://arxiv.org/abs/2605.29360). arXiv:2605.29360. 2026.

<a id="ref-30"></a>[30] [RoboWM-Bench: A Benchmark for Evaluating World Models in Robotic Manipulation](https://arxiv.org/abs/2604.19092). arXiv:2604.19092, v2. 2026.
