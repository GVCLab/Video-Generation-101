# Forcing Atlas 来源与编辑记录

核验日期：2026-12-04。原始条目为版本与日期依据；39 篇包括 CausVid、LongLive、DFoT、Causal-rCM、NAR 等不以 forcing 命名的桥梁或相邻节点。非系统综述，不声称穷尽。

## 检索与纳入

使用网页检索查找 Diffusion Forcing、Self Forcing、2025/2026 video forcing 及近期命名变体，以原始 arXiv、正式会议、作者项目页逐项核对。第三方结果只用于发现候选，不作为机制陈述的唯一依据。检查到 NAR (2026-12-02)；检索截至本日未纳入更晚首发的 forcing 主题节点。音频视频、纯动作或其他领域同名 forcing 不作穷尽收录。

## 核验层级

Diffusion Forcing v4 的 method / independent noise、Self Forcing v2 的 Algorithm 1 和 §3.2–3.3、Rolling Forcing 的 §3.2 / rolling diffusion window 已核正文。其他条目以原始摘要或作者 / 正式会议页面核验。没有将其标为全文精读或独立复现；未核实的正式发表状态未写入页面。Flex 仅以 PMLR 年份标识，不伪造首发日。

## 动画约定

统一位置 i、扩散时间 t/k；位置可表示 latent frame 或 chunk。噪声、偏差、attention 矩阵、分支质量和 verifier 接受结果均为教学构造，没有用于性能排名。SGF 的 clean latent stop-gradient 与 KV writer 梯度分开；Hindsight 的 ST bridge 不等同完整 BPTT；SAF 使用 noisy history，不能画成 clean KV 直接开梯度。

## 原始来源清单

| 方法 | 首发 / 年份 | 核验版本 | 来源 |
|---|---|---|---|
| Diffusion Forcing | 2024-07-01 | arXiv:2407.01392v4 | [Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion](https://arxiv.org/abs/2407.01392) |
| CausVid | 2024-12-10 | arXiv:2412.07772v4 | [From Slow Bidirectional to Fast Autoregressive Video Diffusion Models](https://arxiv.org/abs/2412.07772) |
| DFoT / History Guidance | 2025-02-10 | arXiv:2502.06764v2 | [History-Guided Video Diffusion](https://arxiv.org/abs/2502.06764) |
| Self Forcing | 2025-06-09 | arXiv:2506.08009v2 | [Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion](https://arxiv.org/abs/2506.08009) |
| LongLive | 2025-09-26 | arXiv:2509.22622v2 | [LongLive: Real-time Interactive Long Video Generation](https://arxiv.org/abs/2509.22622) |
| Rolling Forcing | 2025-09-29 | arXiv:2509.25161v1 | [Rolling Forcing: Autoregressive Long Video Diffusion in Real Time](https://arxiv.org/abs/2509.25161) |
| Self-Forcing++ | 2025-10-02 | arXiv:2510.02283v1 | [Self-Forcing++: Towards Minute-Scale High-Quality Video Generation](https://arxiv.org/abs/2510.02283) |
| Deep Forcing | 2025-12-04 | arXiv:2512.05081v1 | [Deep Forcing: Training-Free Long Video Generation with Deep Sink and Participative Compression](https://arxiv.org/abs/2512.05081) |
| Flex-Forcing | 2026 | PMLR 306, 2026 | [Flex-Forcing: Towards a Unified Autoregressive and Bidirectional Video Diffusion Model](https://proceedings.mlr.press/v306/ma26b.html) |
| Causal Forcing | 2026-02-02 | arXiv:2602.02214v5 | [Causal Forcing: Autoregressive Diffusion Distillation Done Right for High-Quality Real-Time Interactive Video Generation](https://arxiv.org/abs/2602.02214) |
| Light Forcing | 2026-02-04 | arXiv:2602.04789v4 | [Light Forcing: Accelerating Autoregressive Video Diffusion via Sparse Attention](https://arxiv.org/abs/2602.04789) |
| Motion Forcing | 2026-03-11 | arXiv:2603.10408v2 | [Motion Forcing: A Decoupled Framework for Robust Video Generation in Motion Dynamics](https://arxiv.org/abs/2603.10408) |
| Sparse Forcing | 2026-04-23 | arXiv:2604.21221v1 | [Sparse Forcing: Native Trainable Sparse Attention for Real-time Autoregressive Diffusion Video Generation](https://arxiv.org/abs/2604.21221) |
| Forcing-KV | 2026-05-10 | arXiv:2605.09681v1 | [Forcing-KV: Hybrid KV Cache Compression for Efficient Autoregressive Video Diffusion Models](https://arxiv.org/abs/2605.09681) |
| Causal Forcing++ | 2026-05-14 | arXiv:2605.15141v4 | [Causal Forcing++: Scalable Few-Step Autoregressive Diffusion Distillation for Real-Time Interactive Video Generation](https://arxiv.org/abs/2605.15141) |
| Future Forcing | 2026-05-28 | arXiv:2605.30083v1 | [Future Forcing: Future-aware Training-free KV Cache Policy for Autoregressive Video Generation](https://arxiv.org/abs/2605.30083) |
| Next Forcing | 2026-06-09 | arXiv:2606.11187v2 | [Next Forcing: World Action Modeling with Multi-Chunk Prediction](https://arxiv.org/abs/2606.11187) |
| Causal-rCM | 2026-06-24 | arXiv:2606.25473v1 | [Causal-rCM: A Unified Teacher-Forcing and Self-Forcing Open Recipe for Autoregressive Diffusion Distillation in Streaming Video Generation and Interactive World Models](https://arxiv.org/abs/2606.25473) |
| MV-Forcing | 2026-07-06 | arXiv:2607.05376v2 | [MV-Forcing: Long Multi-View Video Generation via 4D-Grounded Spatio-Temporal Self-Forcing](https://arxiv.org/abs/2607.05376) |
| Self Gradient Forcing | 2026-07-22 | arXiv:2607.20368v2 | [Self Gradient Forcing: Native Long Video Extrapolation](https://arxiv.org/abs/2607.20368) |
| FreqForcing | 2026-07-29 | arXiv:2607.27110v3 | [FreqForcing: Autoregressive Long Video Generation via Spectral Self-Anchoring](https://arxiv.org/abs/2607.27110) |
| Mask Forcing | 2026-09-08 | arXiv:2609.09123v1 | [Mask Forcing: Improving Autoregressive Video Diffusion Distillation via Dual-Noise Masking Rollout](https://arxiv.org/abs/2609.09123) |
| Recency Forcing | 2026-09-17 | arXiv:2609.19729v1 | [Recency Forcing: Bridging the Long-Horizon Gap in Autoregressive Video Generation](https://arxiv.org/abs/2609.19729) |
| Self-Aligned Forcing | 2026-09-29 | arXiv:2609.38114v1 | [Self-Aligned Forcing: Streaming Video Diffusion with Differentiable Noisy History](https://arxiv.org/abs/2609.38114) |
| Prospective Forcing | 2026-10-10 | arXiv:2610.14654v1 | [Prospective Forcing: Learning to Look Ahead for Autoregressive Long Video Diffusion](https://arxiv.org/abs/2610.14654) |
| Speculative Forcing | 2026-10-15 | arXiv:2610.22347v1 | [Speculative Forcing for Efficient Autoregressive Video Generation](https://arxiv.org/abs/2610.22347) |
| Direct Forcing | 2026-10-22 | arXiv:2610.30861v2 | [Direct Forcing: Single-Stage Training with Representation-Space Supervision for Few-Step Autoregressive Video Generation](https://arxiv.org/abs/2610.30861) |
| Any Forcing | 2026-10-30 | arXiv:2610.42031v1 | [Any Forcing: Any-Step Generality and One-Step Stability for Autoregressive Video Generation](https://arxiv.org/abs/2610.42031) |
| dKV Forcing | 2026-11-01 | arXiv:2611.01648v3 | [dKV Forcing: Separating Generation and Memory Representations through a Differentiable KV Cache](https://arxiv.org/abs/2611.01648) |
| Disen-Forcing | 2026-11-02 | arXiv:2611.02822v1 | [Disen-Forcing: Disentangling Semantic Anchoring from Motion for Autoregressive Video Diffusion](https://arxiv.org/abs/2611.02822) |
| Trajectory Forcing | 2026-11-06 | arXiv:2611.09096v1 | [Trajectory Forcing: Exploiting Diffusion Trajectories for Autoregressive Long Video Generation](https://arxiv.org/abs/2611.09096) |
| Hindsight Forcing | 2026-11-20 | arXiv:2611.27074v1 | [Hindsight Forcing: Learning Better History from the Future in Autoregressive Video Diffusion](https://arxiv.org/abs/2611.27074) |
| Mass Forcing | 2026-11-22 | arXiv:2611.29618v1 | [Mass Forcing: On-Policy Mass-Aware Distillation for Autoregressive Video Generation](https://arxiv.org/abs/2611.29618) |
| Dynamics Forcing | 2026-11-22 | arXiv:2611.29839v1 | [Dynamics Forcing: Mitigating Error Accumulation in Causal Video World Models](https://arxiv.org/abs/2611.29839) |
| Draft Forcing | 2026-11-23 | arXiv:2611.30328v2 | [Draft Forcing: Target-guided Speculative Drafting and Learned Verifier for Autoregressive Video Generation](https://arxiv.org/abs/2611.30328) |
| Particle Forcing | 2026-11-27 | arXiv:2611.37479v1 | [Particle Forcing: Guiding Spatio-Temporal Layouts, Learning Physics-Aware Generation](https://arxiv.org/abs/2611.37479) |
| Collaborative Forcing | 2026-11-27 | arXiv:2611.37541v1 | [Collaborative Forcing: eRank-Guided Burst Scheduling for Autoregressive Video Generation](https://arxiv.org/abs/2611.37541) |
| Semantic Forcing | 2026-11-30 | arXiv:2611.41909v2 | [Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation](https://arxiv.org/abs/2611.41909) |
| NAR · Native AR | 2026-12-02 | arXiv:2612.04334v1 | [Native Autoregressive Few-step Video Diffusion Model](https://arxiv.org/abs/2612.04334) |

## 维护

本仓库版本化网页源文件位于 `assets/forcing-atlas/`，包含四个静态文件，可直接由手册构建流程分发。本地另有独立 Sites checkout（`experiments/forcing-atlas/`），不包含在本次主仓库提交；如继续维护独立托管版本，需同步相应网页文件。网页不依赖外部 JS、字体、API 或模型下载。
