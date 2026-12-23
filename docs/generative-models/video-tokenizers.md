<a id="tokenizercodec"></a>

# 视频表示、Tokenizer 与编码

定位细线损失时，可用[缩放与 VAE 的误差对照表](../video-comparisons.md)区分预处理损失和潜变量重建损失。

> **3 分钟直觉导读**　把猫跑过草地的原片先压缩再还原，草叶纹理也许变淡，尾巴甩动却应该还看得见。编码器留下的是生成器能处理的数字，解码器负责把数字还原成画面。短片比照片多了一条时间轴，所以压缩既可以缩小单帧网格，也可以减少时间位置。先比较原片与重建，再比较生成质量；张量变小还不能告诉我们最终文件占多少字节。试试 [Token 计算器](../../assets/token-calculator/index.html)。

介绍连续潜变量、离散代码、视频编解码和实际码率的区别。

**前置知识：** 神经网络、视频张量。

**使用步骤：** 确定表示形状、时间压缩及因果性 → 分别测量重建误差和生成效果 → 只有存在实际码流时再报告码率。


## 1. 输出表示与编码接口

视频 tokenizer 的最小接口是

```math
z=E(x),\qquad \hat x=D(z),
```

其中 $x$ 是已知视频，$z$ 是供重建或上层 generator 使用的表示。这个定义没有自动包含未来分布、熵编码或实时服务。

### 1.1 三个经常混用的层级

| 名称 | 最小组成 | 可以报告 | 不能自动报告 |
|---|---|---|---|
| **representation tokenizer** | encoder、latent/token 接口、decoder | shape、token 数、重建、encode/decode 成本 | bpp、bitrate、可交换文件 |
| **learned codec** | tokenizer + 有限精度表示 + 可解码码流格式；常见实现另含概率模型与熵编码器 | 实际文件大小、bpp/bitrate、rate–distortion | 随机访问、标准兼容或生成质量，除非另测 |
| **generative codec / compression** | learned codec + 感知、对抗或生成式先验补偿被丢信息 | rate–distortion–perception、时间稳定、幻觉率 | “补出的细节就是原始事实” |

因此：continuous VAE 若只输出 latent 张量而没有可解码码流，仍只是表示压缩接口；VQGAN 有离散代码和感知/对抗 decoder，也不自动成为可传输 codec [[2]](#ref-2)；Divot 的 diffusion de-tokenizer 是生成式反解码机制，但没有码流规格就仍不是 learned codec [[11]](#ref-11)。

若任务是“同一历史之后采样多个合理未来”，latent 表达的是未来不确定性，应转到[变分视频生成](variational-generation.md)。两者都可能有 Gaussian latent 和 KL，却不是同一个问题。

### 1.2 表示、因子分解、训练目标是三条轴

![三条视频 token 生成路线：连续 latent 路线将 RGB 视频编码为连续时空 latent，再由 diffusion、flow 或 continuous autoregressive head 建模并解码；离散 token 路线先量化为 code IDs，再用 categorical AR 或 masked generator 预测；masked/discrete diffusion 路线对离散格点做遮盖或离散噪声恢复。图中强调 representation、factorization、training head 与 deployment claim 不等价。](../../assets/diagrams/video-token-generation-routes.png)

图的阅读顺序是：先确定表示采用连续潜变量、离散代码还是图像块；再确定预测顺序及可访问上下文，例如因果自回归或双向掩码；随后确定分类、去噪或流匹配等训练目标。扩散和流匹配描述生成动力学及目标，并不等同于沿视频时间轴的概率因子分解。最后分别检查延迟、流式推理与编码能力。一个 tokenizer 可以接多个 generator，一个 generator family 也可以换 tokenizer。

本章固定三个术语，避免把所有单元都叫 token：

- **continuous latent**：浮点或量化后的连续张量元素；
- **discrete code / token ID**：来自有限状态集合的离散符号；
- **patch token**：Transformer 接收的序列单元，可能承载连续向量，也可能承载离散 code embedding。

<a id="2-hybrid"></a>

## 2. 连续、离散与混合表示

### 2.1 Continuous latent

连续 tokenizer 输出

```math
z\in\mathbb R^{B\times C_z\times T'\times H'\times W'}.
```

Gaussian diffusion 或 flow 通常直接在该欧氏空间建模。优点是无最近邻量化误差、梯度路径直接；代价是 latent 尺度、通道数、dtype 和分布几何都会影响上层学习。没有编码精度和码流格式，就不能从 shape 推出实际 bitrate；固定精度序列化也可形成码流，不一定使用熵编码。

CV-VAE 以连续 3D VAE 对齐已有 image-VAE latent，核心是兼容现有 latent generator [[6]](#ref-6)。OmniTokenizer 用 spatial window attention 与 temporal causal attention 联合处理图像和视频，并分别发布 VAE 与 VQVAE 模式 [[7]](#ref-7)。“一个项目有两类 checkpoint”不等于一个样本同时使用 hybrid latent。

### 2.2 VQ：learned codebook

VQ-VAE 将 encoder 输出映射到最近的 codebook 向量 [[1]](#ref-1)：

```math
j^*=\arg\min_j\lVert z_e(x)-e_j\rVert_2^2,
\qquad z_q(x)=e_{j^*}.
```

典型目标是

```math
\mathcal L_{\mathrm{VQ}}
=\mathcal L_{\mathrm{rec}}
+\lVert \mathrm{sg}[z_e]-e_{j^*}\rVert_2^2
+\beta\lVert z_e-\mathrm{sg}[e_{j^*}]\rVert_2^2,
```

其中 $\mathrm{sg}$ 表示前向不变、反向梯度为零；codebook 项更新选中的码字，commitment 项约束 encoder 输出。由于最近邻选择本身不可微，重建损失通常通过 straight-through estimator 把 decoder 的梯度近似传回 encoder；这不是最近邻操作的精确梯度。码本也可用 EMA 更新替代上式中的梯度更新。VQ 的主要风险是量化误差、dead codes、usage 不均和序列过长。TATS 把 3D-VQGAN 与 time-sensitive Transformer 结合 [[3]](#ref-3)，MAGVIT 则把 3D tokenizer 接到 masked parallel generator [[4]](#ref-4)；两者都说明 tokenizer 与 generator 应拆开归因。

### 2.3 Lookup-free：LFQ、FSQ 与 BSQ 不是同一个算法

| 机制 | 离散化核心 | 显式 learned codebook | 关键边界 |
|---|---|---|---|
| **LFQ** | 逐维 sign / binary assignment | 否 | MAGVIT-v2 的 entropy penalty 是训练正则，不是 entropy coder [[5]](#ref-5) |
| **FSQ** | 每个标量量化到有限 levels，笛卡尔积形成状态 | 否 | nominal 状态数与实际码长需分开；项目的 FSQ checkpoint 不等于 hybrid |
| **BSQ** | 投影、$\ell_2$ 球面归一化后 sign quantization | 否 | 与 LFQ 都 lookup-free，但球面几何不同；BSQ-ViT 另接 AR 概率模型与算术编码 [[9]](#ref-9) |

MAGVIT-v2 用 LFQ 支撑更大隐式词表与 LM 视觉生成 [[5]](#ref-5)，但论文标题不构成“任意 LM 普遍胜过 diffusion”的定理。BSQ-ViT 是本章目标集合中唯一明确跨到实验性实际码流层的正式论文：约 300M 的 AR 概率模型加 adaptive arithmetic coding，并报告实际 bpp / rate–distortion [[9]](#ref-9)。这仍不等于已定义标准容器、随机访问和跨实现兼容。

### 2.4 Hybrid 必须发生在同一个样本规格内

真正的 hybrid 至少要求一个样本同时传递两类互补表示：

1. **离散主码 + 连续残差**：HART 用离散 token 表示粗结构，再由连续 residual diffusion 补细节 [[10]](#ref-10)；主要证据来自图像，不能直接外推视频时序。
2. **离散流 + 连续流**：TVC 在超低码率视频压缩中联合编码两条流，并实际评估码流 [[16]](#ref-16)。这是 codec 证据，不是视频生成排名。

VidTok、OmniTokenizer、Cosmos 或 VideoRAE 各自提供 continuous/discrete 模式时，应按具体 checkpoint 判断；两种模式并列发布不是 hybrid。

<a id="3-shape"></a>

## 3. 表示大小与实际码率

设 RGB 视频、连续 latent 和离散 code map 分别为

```math
x\in\mathbb R^{B\times C\times T\times H\times W},\quad
z\in\mathbb R^{B\times C_z\times T'\times H'\times W'},\quad
i\in\{1,\ldots,K_c\}^{B\times T'\times H'\times W'}.
```

必须分别报告

```math
r_t=\frac{T}{T'},\qquad
r_{hw}=\frac{HW}{H'W'},\qquad
r_{grid}=\frac{THW}{T'H'W'},
```

```math
r_{elem}=\frac{CTHW}{C_zT'H'W'},\qquad
N_{token}=T'H'W'.
```

上面的 $N_{token}$ 是**每个样本**的网格位置数；形状相同且没有 padding 的 batch 共含 $B\,T'H'W'$ 个位置。若一个位置包含多个 codebook 或多个符号，实际符号数还要乘对应数量，不能把位置数直接当作总符号数。

```mermaid
flowchart LR
    X[输入视频网格] --> E[编码器]
    E --> Z[连续 latent]
    E --> Q[离散代码]
    Z --> G[网格账：时间与空间位置]
    Z --> B[张量账：元素数与 dtype]
    Q --> G
    Q --> N[名义容量：token 数与词表]
    Z --> F[有限精度与位流编码]
    Q --> F
    F --> S[实测位流账：文件大小、bpp、码率]
```

四个计算维度分别回答：网格位置减少多少、张量元素和字节是多少、离散代码的名义容量是多少，以及可解码文件实际占多少位。码流编码可采用固定长度或熵编码；实测文件还要计入 header、chunk、index 与 side information，bitrate 需要时长或 FPS。Cosmos 官方示例把 `[1,3,9,512,512]` 变成 continuous `[1,16,3,64,64]` 或 discrete `[1,3,64,64]` [[20]](#ref-20)：精确 $r_t=3$、$r_{hw}=64$、$r_{grid}=192$、continuous $r_{elem}=36$；名义 $t4s8s8$ 的长片渐近值才是 $r_{grid}=256$、$r_{elem}=48$。配置名不能替代有限 clip 的实际 shape。

### 3.1 四个计算维度各自回答什么

- $r_t$：该有限 clip 的实际时间位置降幅，不保证等于配置 nominal factor；
- $r_{hw}$：每帧空间位置数降幅；
- $r_{grid}$：时空位置总数降幅，常被粗写成 $f_t f_h f_w$；
- $r_{elem}$：再计输入通道 $C$ 与 latent 通道 $C_z$，仍未计 dtype；
- $N_{token}$ 与 $\log_2K_c$：描述单码本理论容量；若每个符号独立用固定整数位存储，需要 $\lceil\log_2K_c\rceil$ bit，再计多个码本、padding 和辅助数据；
- actual bpp / bitrate：必须来自真实 bitstream 文件；bitrate 还要给 FPS 或 duration。

若 continuous latent 是 FP16、输入是 8-bit RGB，存储字节账与 $r_{elem}$ 不同。沿用上面的 Cosmos shape，输入有 $3\times9\times512\times512=7{,}077{,}888$ 个 8-bit 元素，latent 有 $16\times3\times64\times64=196{,}608$ 个 FP16 元素；忽略布局与元数据时分别占 7,077,888 和 393,216 字节，张量字节比是 18:1，而非网格的 192:1 或元素的 36:1。这是内存或原始张量序列化的理论账，尚未比较实际视频编码文件或验证可解码码流。

若离散符号分布偏斜，熵编码后的平均码长可低于 $\log_2K_c$；但 header、mask、长度和随机访问索引又会增加真实文件大小。比较 codec 时还应声明 RGB/YUV、原始尺寸和时长、容器与 side information 是否计入，以及共享 decoder 权重的摊销方式；单条短视频与大量视频复用同一 decoder 的总成本可能不同。

对单个视频，设按声明口径计入的实际文件或码流大小为 $L$ bit、原始帧总数为 $T$、分辨率固定为 $H\times W$、有效时长为 $D$ 秒，一种常用口径是

```math
\mathrm{bpp}=\frac{L}{THW},\qquad
\mathrm{bitrate}=\frac{L}{D}\ \text{bit/s}.
```

这里 bpp 是每**帧像素位置**的位数，不再按 RGB 的三个通道除一次。若视频为恒定帧率 $f$ 且每帧显示 $1/f$ 秒，$D=T/f$，则 $\mathrm{bitrate}=\mathrm{bpp}\times H W f$。变帧率、丢帧、非标准末帧时长或音视频复用时，应使用实际时间戳与声明的计费范围；若文件包含音频或容器数据，不能把总大小直接称作视频编码载荷。不同分辨率的帧还需要以实际像素位置总数替代 $THW$。

**多视频汇总也要声明分母。** 全集 bpp 可用总位数除以所有视频的像素位置总数；逐视频 bpp 的算术平均则让每段视频权重相同，二者通常不同。例如两段同分辨率视频分别为 100 帧和 10 帧，bpp 为 0.1 和 0.5：逐视频平均为 0.3，而按像素位置加权的全集 bpp 约为 0.136。类似地，全数据集码率是总位数除以总时长，不一定等于逐视频码率的简单平均。比较方法时应固定汇总方式，并明确失败或无法解码的视频如何计入，避免只在成功子集上报告漂亮的平均值。

**算例：** 假设单段输入为 9 帧、512×512，每秒 24 帧，离散网格为 $3\times64\times64=12{,}288$ 个位置，每位置一个、词表为 1,000 的符号。逐符号固定位宽需要 10 bit，纯符号载荷为 122,880 bit。以每帧像素为分母，载荷约为 $122{,}880/(9\times512\times512)=0.0521$ bit/pixel/frame；按时长 $9/24$ 秒计算，载荷约 327,680 bit/s。实际文件还需计入标头、对齐、边信息等；不同论文对 bpp 的分母、模型权重和容器开销口径可能不同，应明确记录。

多符号打包也可使平均固定位数接近 $\log_2 K_c$，无需限制每个符号独占整数位。即使不使用熵编码，只要码流与解码规则足够完整、能实际解码，也可测量其码率；例如近期已有不使用熵编码的[学习式图像压缩研究](https://arxiv.org/abs/2605.23323)，但这并非对视频方法性能的推断。

### 3.2 码流成熟度 BS0–BS3

这里的 **BS0–BS3** 只描述 bitstream maturity，不等于全书[评测证据 L0–L7](../evaluation.md)梯度。

| 等级 | 规格 | 能否叫实际 codec |
|---|---|---|
| BS0 | 只缩小 continuous tensor | 否；只能报 shape、elements、dtype/storage |
| BS1 | 产生 discrete symbols/bits，只报 token 数、词表位数或 nominal bpp | 尚不能报告实测码流码率；缺少实际文件与解码验证 |
| BS2 | 有可解码码流和实际 bpp–RD 实验；可使用固定长度或熵编码 | 可称实验性 learned codec，但仍需核开放 artifact |
| BS3 | 可交换 bitstream、header、随机访问、版本语法与独立 decoder | 可审计部署规格；本章目标列表中无完整 BS3 证据 |

InfoTok 的 $\mathrm{BPP}_{16}$ 是 token 数乘 nominal bits 并加 mask cost，不是 entropy-coded bitstream；其 FSQ levels 为 $8^3 5^3=64{,}000$，也不严格等于 $2^{16}=65{,}536$ [[17]](#ref-17)。MAGVIT-v2 的 entropy penalty 是正则项，不是 coder。跨进程使用码流与明确版本的 decoder 恢复视频，是可复现 codec 验收的强证据；文件扩展名不决定能否测码率，公开 decoder 则决定外部人员能否独立验证。

<a id="4-causal-codec-streaming"></a>

## 4. 时间压缩与因果性

### 4.1 四种不能混写的时间边界

| 规格 | 当前输出可看什么 | 代表性提醒 |
|---|---|---|
| noncausal / full-clip | 整段过去与未来 | LARP 的 holistic queries 读完整视频；AR prior 只描述 latent 次序 [[13]](#ref-13) |
| frame-causal | 当前和更早帧 | 需用任意未来扰动做 prefix-invariance |
| block-causal | 当前块内可双向，只禁止读取未来块 | ElasticTok 是 4-frame block-causal，不应写成逐帧 causal [[12]](#ref-12) |
| chunk-causal implementation | 以 cache、warm-up、overlap/crop 处理分块 | 是否等价于 full-clip、是否可逐帧提交要另测 |

一种常见首帧锚定规则是

```math
T'=1+\left\lfloor\frac{T-1}{f_t}\right\rfloor
=\left\lceil\frac{T}{f_t}\right\rceil,
```

但不同实现有不同 padding、stride、chunk 和 crop，**实际 API 输出 shape 优先于公式或型号名**。Cosmos 明确第一个 temporal token 锚定第一帧 [[20]](#ref-20)；HunyuanVideo 公开 CausalConv3D、名义 $t4s8s8$ 与 16 latent channels，这足以核 shape，不足以推 bitrate [[21]](#ref-21)。

例如，若某实现采用上述首帧锚定规则且 $f_t=4$，输入 9 帧得到 3 个时间位置：$z_0,z_1,z_2$。这只说明输出长度；后两个位置各自能读取哪些帧，仍需由实际卷积、padding 与缓存实现确定，其感受野可以重叠。分块执行还需声明 cold start/reset 或携带上一块 cache，以及 warm-up、overlap、crop 和可提交输出的规则，并比较不同策略的接缝。

causal codec 不推出上层生成器也因果，因果生成器也不自动提供流式提交或实时期限；首帧延迟、稳态速度、deadline、峰值显存和质量漂移都需按完整系统测量。

### 4.2 Prefix-invariance 是最小因果证据

构造长度相同的 $x,x'$，让二者到输入帧 $b$ 为止完全相同、之后任意不同。frame-causal 规格要求

```math
E(x)_{\le m(b)}=E(x')_{\le m(b)},\qquad
D(E(x))_{\le b}=D(E(x'))_{\le b}.
```

其中 $b$ 是输入帧边界，$m(b)$ 是按实际时间压缩和感受野可在该边界提交的 latent 位置；二者一般不相等。须固定输入长度、padding、预处理、模型状态与随机数，并只比较已提交的对应输出；若 encoder 或 decoder 随机，也应固定随机数或比较相应条件分布。block-causal 只在允许的块边界验收。

上述第二式只检验 **encoder–decoder 组合**对视频前缀的依赖，不能单独证明 decoder 对任意 latent 输入因果：encoder 的输出可能没有触发 decoder 中潜在的未来依赖。若要声明 decoder 本身满足因果规格，还应单独构造长度相同、已提交 latent 前缀相同而后续 latent 不同的 $z,z'$，检查对应已提交像素前缀是否不变；边界映射应以 decoder 的实际依赖和提交规则为准，而不是默认每个 latent 只影响一帧。测试应覆盖多个边界、输入与扰动，并区分数值容差内的差异；有限测试通过只提供所测条件下的证据，不能代替对架构和实现的完整审计。

还应比较 full-clip 与不同 chunk size/cache 策略的输出：未来变化影响已提交前缀会反驳对应的因果声明；full/chunk 不一致则反驳该设置下的**分块等价性**声明，但单凭它不能断定模型非因果，差异也可能来自 cache reset、padding、边界或数值实现。仅有 prefix-invariance 也不能证明已经达到实时吞吐或端到端 streaming。

VidTwin 的 backbone temporal attention 有 causal mask，但 structure Q-Former 查询整段时间序列，不能据此声称端到端 prefix-causal [[15]](#ref-15)。KVAE 的 attention-free causal Conv3D 和公开 cache/chunk 接口是较强实现证据，但并发 cache、chunk 等价性、reset seam 与延迟仍需实测 [[22]](#ref-22)。

<a id="5-reconstruction-ceiling"></a>

## 5. 重建与生成质量

固定 $E,D$ 后，$D(E(x))$ 决定输入中的哪些差异还能被可靠恢复。如果文字、小物体、高速运动或微小视差在 latent 中不可区分，上层 generator 无法从同一个 latent 稳定恢复原事实。这是 tokenizer 对**输入忠实度**的表示上限。

它不是“美学质量”的严格上限：perceptual/adversarial decoder 或 diffusion de-tokenizer 可以补出锐利、合理却不是输入事实的纹理。至少分栏报告：

- pixel fidelity：PSNR、SSIM 与区域误差；
- perceptual similarity：LPIPS 等，但不把锐利当忠实；
- temporal stability：运动边缘、闪烁、切镜、循环重编码；
- factual detail：OCR、人脸、小物体、数量、手部与关系；
- boundary robustness：短片、首末帧、非整除尺寸、chunk/reset seam；
- encode/decode system cost：wall-clock、峰值显存、设备、batch、dtype、分辨率。

更高 reconstruction 分数也不保证更好 generation：latent 可能尺度不稳、几何不规则、序列过长或含上层难以预测的局部细节。归因时应尽可能固定训练数据、生成器、采样协议与训练预算，并同时报告 reconstruction 和 downstream generation。但不同 tokenizer 的序列长度、通道或离散/连续接口可能不同，无法总是同时固定架构、latent 预算和 FLOPs；此时应分别做可行的对照，例如固定生成器规模比较实际成本，再固定总训练计算预算比较质量，并明确必要的输入头或输出头适配。还应报告各自的 token 数、训练与推理成本，以及 tokenizer 自身的训练成本；这些控制只能缩小混杂因素，不能把所有变化都完全归因于表示本身。

<a id="paper-2612-28335"></a>

### 压得清楚与预测得准能否同时成立

[Control-Aware Tokenization for Video World Models of Physical Interaction](https://arxiv.org/abs/2612.28335)（2026-12-17 预印本）　Control-Aware Tokenization 让动作条件预测损失参与编码器适配，随后冻结编码器并重新拟合解码器。作者表 3 中，机械臂任务的域内多步预测 PSNR 从原始 SD-VAE 的 32.77 dB 到仅重建微调的 41.12 dB，再到增加控制目标的 42.18 dB。前一步已贡献 8.35 dB。直接和冻结的原模型比较会把领域适配的收益也记在动作监督上。还应保留同等解码器精修的对照。

<a id="6-20232026"></a>

## 6. 表示方法

### 6.1 Fixed-grid 与量化仍是主干

规则 $T'\times H'\times W'$ 网格最容易 batch、并行与位置对齐。MAGVIT、MAGVIT-v2、CV-VAE、Causal VAE 与 BSQ-ViT分别推进 3D tokenization、lookup-free 量化、image-VAE 兼容、图像—视频联合因果编码和实际熵编码 [[4]](#ref-4) [[5]](#ref-5) [[6]](#ref-6) [[8]](#ref-8) [[9]](#ref-9)。固定网格的代价是：静止背景与快速运动得到相同位置预算。

### 6.2 Adaptive budget：配置可选不等于按样本自适应

必须区分：

- **多 checkpoint / 多配置**：用户选一个固定网格；VidTok、Cosmos、KVAE 的多压缩型号属于此类 [[20]](#ref-20) [[22]](#ref-22) [[23]](#ref-23)。
- **可截断的有序前缀**：ElasticTok 以随机 tail masking 学会变长表示，但部署仍需 length search/selection [[12]](#ref-12)。
- **样本或块自适应**：InfoTok 用 reconstruction-error/ELBO router 选择高信息 token，需额外 decoder pass [[17]](#ref-17)；AdapTok 用 causal scorer 与 IPAL 在预算下分配长度 [[18]](#ref-18)。

“平均 token 少”不是系统效率。必须计入 router/scorer、search NFE、额外 decode、ILP、padding/packing、ragged batching、p95 latency、最坏 token 数与质量尾部。LARP 的 query 数可配置，但一个配置内固定，且 holistic query 看完整视频，不应误归为 causal adaptive tokenizer [[13]](#ref-13)。

### 6.3 Structured latent：改变一个表示单元是什么

- **Holistic queries**：LARP 用 learned queries 聚合整段视频，并以轻量 AR prior 让 latent 更适合后续 AR 建模 [[13]](#ref-13)。其 AR 是 latent 次序约束，不是输入时间因果。
- **Coordinate triplanes**：CoordTok 用 $xy$、$yt$、$xt$ 三个 plane 与坐标 patch reconstruction 表示长视频 [[14]](#ref-14)。作者的 1280-token 数值只在相同 128-frame、128×128 和 decoder 协议内可比较。
- **Structure/dynamics branches**：VidTwin 将两类 latent 分支分开 [[15]](#ref-15)；架构命名不是语义解耦充分证据，必须 swap、probe 与干预。
- **INR-weight latent**：NeRV-Diffusion 把整段视频编码成实例 INR 的网络权重，再让 DiT 在 weight latent 上去噪 [[19]](#ref-19)。这改变了 denoiser 的几何先验，也引入权重对称性、实例拟合误差与跨时长泛化问题。

### 6.4 Generator-aware 与 semantic representation

只优化 reconstruction 的 latent 未必易于生成或理解。LARP 在 tokenizer 训练中加入轻量 AR prior [[13]](#ref-13)；Divot 学 continuous semantic representation，并用 diffusion generative de-tokenizer 与 GMM prior 支持理解/生成 [[11]](#ref-11)。这类方法必须在固定上层模型和总算力下对照，否则收益可能来自额外 generator 容量。

2026 的 V-RAE 与 VideoRAE 进一步用 frozen video foundation features 或 representation alignment，让 latent 同时保留感知与语义结构 [[24]](#ref-24) [[25]](#ref-25)。两者截至核验日均是预印本：

- V-RAE 的时间规格依 encoder variant 而变；DINO/SigLIP/EUPE 变体是 chunk-causal，V-JEPA2.1 变体非因果，chunk 内仍可双向；
- VideoRAE 分别提供 continuous 与 multi-codebook SimVQ 模式，不是一个 hybrid latent；其完整视频 encoder 没有提出 causal 规格；
- 两者的受控 generation 实验支持“更可生成的表示”假设，但尚不能写成社区共识。

## 7. 代表工作

| 首次公开 / 正式状态 | 节点 | 真正改变的轴 | 码流级别 | 不能越界的结论 |
|---|---|---|---|---|
| 2017 / NeurIPS 2017 | VQ-VAE [[1]](#ref-1) | learned codebook 离散表示 | BS1 | 基础视频实验不等于现代高清性能 |
| 2021 / CVPR 2021 | VQGAN [[2]](#ref-2) | 感知/对抗离散 decoder | BS1 | 锐利不等于输入忠实或实际 codec |
| 2022 / ECCV 2022 | TATS [[3]](#ref-3) | 3D-VQGAN + 时序 Transformer | BS1 | 长 rollout 不等于无漂移 |
| 2022 / CVPR 2023 | MAGVIT [[4]](#ref-4) | 3D VQ + masked parallel generation | BS1 | tokenizer 与 generator 收益需拆分 |
| 2023 / ICLR 2024 | MAGVIT-v2 [[5]](#ref-5) | LFQ 与大隐式词表 | BS1 | entropy regularizer 不是 coder |
| 2024 / NeurIPS 2024 | CV-VAE；OmniTokenizer [[6]](#ref-6) [[7]](#ref-7) | continuous compatibility；joint image-video | BS0 / BS0–1 | checkpoint 兼容与 hybrid 不可混写 |
| 2024 / ICLR 2025 | Causal VAE；BSQ-ViT；ElasticTok；LARP [[8]](#ref-8) [[9]](#ref-9) [[12]](#ref-12) [[13]](#ref-13) | causal joint、BSQ、可截断预算、generator-aware | BS0 / **BS2** / BS0–1 / BS1 | 只有 BSQ-ViT 明确实验性实际码流 |
| 2024 / CVPR 2025 | CoordTok；VidTwin；Divot [[14]](#ref-14) [[15]](#ref-15) [[11]](#ref-11) | triplane、双分支、semantic detokenizer | BS0 | token 数与“解耦”需受控验证 |
| 2025 / ICLR 2026 | InfoTok；NeRV-Diffusion [[17]](#ref-17) [[19]](#ref-19) | 样本自适应；INR weights | BS1 / BS0 | nominal BPP 不是码流；权重 latent 非局部网格 |
| 2025 / CVPR 2026 | AdapTok [[18]](#ref-18) | block-causal 1D adaptive latent | BS1 | scorer、IPAL、ragged cost 必须计入 |
| 2026 / preprint watchlist | V-RAE；VideoRAE；KVAE [[24]](#ref-24) [[25]](#ref-25) [[22]](#ref-22) | semantic representation；更高压缩 causal VAE | BS0–1 | 尚无正式 venue，不写成定论 |

“首次公开年 / 正式发表年”双列避免时间线漂移：例如 MAGVIT 是 2022 arXiv / CVPR 2023，MAGVIT-v2 是 2023 arXiv / ICLR 2024。专题比较优先使用正式状态；全书[时间线](../timeline.md)按首次公开定位并附 venue。

<a id="8-artifact"></a>

## 8. 开放实现

| 实现 | 截止日状态 | 可核验内容 | 不应据此推断 |
|---|---|---|---|
| CV-VAE [![GitHub: AILab-CVC/CV-VAE](https://img.shields.io/github/stars/AILab-CVC/CV-VAE?style=social)](https://github.com/AILab-CVC/CV-VAE) | NeurIPS 2024；官方代码与权重 | continuous video VAE；仓库列出与若干 image-VAE latent 兼容型号 | 任意未公开 image VAE 都可无损替换 |
| OmniTokenizer [![GitHub: FoundationVision/OmniTokenizer](https://img.shields.io/github/stars/FoundationVision/OmniTokenizer?style=social)](https://github.com/FoundationVision/OmniTokenizer) | NeurIPS 2024；官方仓库 | joint image-video；VQVAE 与 VAE 配置 | 两种 checkpoint 自动构成 hybrid |
| Cosmos Tokenizer [![GitHub: NVIDIA/Cosmos-Tokenizer](https://img.shields.io/github/stars/NVIDIA/Cosmos-Tokenizer?style=social)](https://github.com/NVIDIA/Cosmos-Tokenizer) | 官方仓库与模型；代码/模型 license 分开 | continuous/discrete、temporal 4/8、spatial 8/16、API shape | README 性能宣传已被独立复现 |
| HunyuanVideo [![GitHub: Tencent-Hunyuan/HunyuanVideo](https://img.shields.io/github/stars/Tencent-Hunyuan/HunyuanVideo?style=social)](https://github.com/Tencent-Hunyuan/HunyuanVideo) | 作者报告；官方代码与权重 | CausalConv3D VAE、$t4s8s8$、16 channels | 256× 元素压缩或实际 bitrate |
| [VidTok](https://huggingface.co/microsoft/VidTok) | arXiv 2412.13061；项目与模型公开 | continuous-KL 与 discrete-FSQ 型号、causal/noncausal 配置 [[23]](#ref-23) | 截止日已有正式 venue；VCR 就是 bpp |
| KVAE [![GitHub: kandinskylab/kvae](https://img.shields.io/github/stars/kandinskylab/kvae?style=social)](https://github.com/kandinskylab/kvae) | arXiv 2608.05798；代码与权重 | video 2.0 的 $t4s8$、$t4s16$、causal cache/chunk 接口 | 已同行评审；公开 cache 即端到端实时 |
| [VideoRAE](https://github.com/zhxie0117/VideoRAE) | 2026-11-23 核验：仓库提供训练/评测脚本，并链接[预训练权重文件](https://huggingface.co/siuuuuuuxzh/videorae/tree/main) | continuous、discrete 及 V-JEPA 2.1 相关文件；具体接口须按配置核查 [[25]](#ref-25) | 作者项目页仍称模型和代码将发布；仅凭仓库或权重存在不能证明论文中全部生成配置已复现 |

有推理代码不等于有训练代码；有权重不等于训练数据与配方公开；代码许可证、模型许可证和依赖许可证也可能不同。

<a id="9-tokenizerfork-1"></a>

## 9. 实验设计示例

本节是可按任务调整的实验设计示例，尚未在本仓库运行；参数与阈值是示例设置，不是已发布基准或实测结果。

### 9.1 冻结清单

- 数据 snapshot、train/test split、clip 抽样、分辨率与 FPS；
- encoder/decoder 参数量级、latent positions、训练 FLOPs 与优化步数；
- downstream generator 架构、input projection、训练数据、步数、采样器和 seed；
- 评测脚本、硬件、dtype、batch、warm-up 与计时边界。

### 9.2 五个最小可证伪分叉

| 分叉 | 只改变什么 | 必须报告 | 证伪条件 |
|---|---|---|---|
| **量化器替换** | VQ / LFQ / FSQ / BSQ，连同必要的接口适配 | 尽可能匹配 nominal bits 与预算；另报经验 symbol entropy、usage、重建、吞吐、生成和实际码长（如有码流） | 在预先指定的匹配预算下优势消失，不能声称该预算下量化机制带来收益 |
| **因果规格** | full、frame/block causal、chunk/cache | prefix-invariance、full/chunk 等价、reset seam | 未来扰动改变前缀则不满足因果声明；chunk 不等价则不满足相应分块等价声明 |
| **adaptive 成本** | fixed、adaptive、oracle，在同平均/最坏预算下 | router/search/ILP、packing、p95、VRAM、质量尾部 | token 少但 wall-clock/VRAM 不降，或尾部质量崩坏 |
| **生成/语义对齐** | 只换 tokenizer | reconstruction、semantic probe、gFVD/VBench、收敛 AUC | 匹配 generator/FLOPs 后收益消失 |
| **structured 干预** | plane/branch 删除、置换、跨视频 swap | 身份/运动 probe、选择性迁移、重建与生成 | 各分支同样携带全部属性，强解耦主张失败 |

量化器的 nominal bits 可通过配置词表或量化级数尽量对齐，但经验 symbol entropy 是训练后的结果，通常无法同时保证自然匹配；强行增加约束也会改变训练目标。应先按声明的名义容量和计算预算比较，再报告各自的经验熵，必要时在多个可达到的码率点画质量—码率曲线。单符号边际熵也不能直接当作实际码率：符号间依赖、条件概率模型、有限长度及码流开销都会影响最终码长。若接口维度、参数量或训练成本无法完全匹配，应分别列出差异并重复多个训练 seed；这些结果支持的是所测配置下的比较，而非孤立出量化器的全部因果作用。

### 9.3 真实 codec 验收

codec 分支必须额外交付：

1. 编码器实际写出的可解码码流文件（扩展名不限）；
2. 另一进程只凭码流、decoder 与版本 manifest 重建；公开 decoder 才能支持外部独立复现；
3. 文件大小包含 symbols、adaptive mask、长度、header、index 与 side information；
4. 报实际 bpp、rate–distortion、encode/decode FPS、峰值显存和随机访问；
5. 损坏或版本不匹配时给出确定性错误，而非静默解码。

若数字只能由 $N\log_2K$、latent tensor bytes 或“compression ratio”推算，就停留在 BS0/BS1，不能称 actual bitrate。

## 10. 故障诊断

| 症状 | 优先怀疑 | 最小诊断 | 不应立即下的结论 |
|---|---|---|---|
| 平均重建好，文字/人脸坏 | 高频与事实细节被压掉 | OCR、identity、小物体分层评测 | “PSNR 高所以 tokenizer 足够” |
| 静态好，运动闪烁 | temporal bottleneck、chunk seam | 运动边缘、reset/carry、循环重编码 | “单帧 LPIPS 好所以视频好” |
| latent 更短但训练不快 | router、ragged batch、kernel 利用率 | 端到端 wall-clock、p95、padding 浪费 | “token 少等于同比加速” |
| reconstruction 更好，generation 更差 | latent 几何或尺度难学 | 固定 generator 的收敛 AUC 与分布统计 | “decoder 还不够大” |
| branch 名称清晰但 swap 无选择性 | 未真正解耦 | probe、交换、干预 | “结构/动态标签就是因果因素” |
| nominal bpp 很低但无文件 | 缺实际码流、解码规则或 side-info | 导出 `.bin` 并独立解码 | “已达到 codec 码率” |
| causal full-clip 好，chunk 接缝坏 | cache、pad/crop、warm-up 不一致 | 多 chunk size、reset/carry、prefix test | “causal 就能无缝 streaming” |

停止继续堆 tokenizer 容量的条件：若在相同 latent budget 与 generator 下，连续两轮只提高感知锐度，却不改善 OCR/身份/运动忠实、下游生成或端到端成本，应先定位 encoder 信息损失、decoder 幻觉、latent 几何和系统 packing，而不是继续扩大 decoder。

## 11. 相关专题

- continuous latent 常接[扩散模型](diffusion-models.md)或 [Flow / Consistency](flow-consistency-models.md)；
- discrete code ID 常接[自回归生成](autoregressive-generation.md)或[掩码生成](masked-generation.md)；
- stochastic future posterior/prior 属于[变分视频生成](variational-generation.md)，不是本章 codec 记录表；
- causal codec 只有与 causal generator、cache、commit policy 和 SLO 共同闭合，才进入[因果流式生成](causal-streaming-generation.md)；
- 系统中的 checkpoint、训练、部署与 license 边界见[视频基础模型](../foundation-models.md)；
- 全局评测预算、人工评测与证据梯度见[评测指南](../evaluation.md)。

建议阅读顺序：第 1 节先确定交付物，第 3 节核四个计算维度，第 4 节做因果边界测试，第 5–7 节理解生成上限和技术分叉，最后用第 9–10 节写可证伪实验。完整检索式、纳排、证据等级和实现快照见[研究日志](../../sources/research_20260830_video_representation_tokenizers.md)。


<a id="资料版本"></a>

*原资料覆盖日期：2026-08-30。后续核验时间见各条目。*

## 参考文献

<a id="ref-1"></a>[1] [Neural Discrete Representation Learning](https://papers.nips.cc/paper/2017/hash/7a98af17e63a0ac09ce2e96d03992fbc-Abstract.html). Aaron van den Oord, Oriol Vinyals, Koray Kavukcuoglu. NeurIPS 2017.

<a id="ref-2"></a>[2] [Taming Transformers for High-Resolution Image Synthesis](https://openaccess.thecvf.com/content/CVPR2021/html/Esser_Taming_Transformers_for_High-Resolution_Image_Synthesis_CVPR_2021_paper.html). Patrick Esser, Robin Rombach, Björn Ommer. CVPR 2021.

<a id="ref-3"></a>[3] [Long Video Generation with Time-Agnostic VQGAN and Time-Sensitive Transformer](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/5950_ECCV_2022_paper.php). Songwei Ge et al. ECCV 2022.

<a id="ref-4"></a>[4] [MAGVIT: Masked Generative Video Transformer](https://openaccess.thecvf.com/content/CVPR2023/html/Yu_MAGVIT_Masked_Generative_Video_Transformer_CVPR_2023_paper.html). Lijun Yu et al. CVPR 2023.

<a id="ref-5"></a>[5] [Language Model Beats Diffusion - Tokenizer is key to visual generation](https://proceedings.iclr.cc/paper_files/paper/2024/hash/036912a83bdbb1fd792baf6532f102d8-Abstract-Conference.html). Lijun Yu et al. ICLR 2024.

<a id="ref-6"></a>[6] [CV-VAE: A Compatible Video VAE for Latent Generative Video Models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1787533e171dcc8549cc2eb5a4840eec-Abstract-Conference.html). Sijie Zhao et al. NeurIPS 2024.

<a id="ref-7"></a>[7] [OmniTokenizer: A Joint Image-Video Tokenizer for Visual Generation](https://proceedings.neurips.cc/paper_files/paper/2024/hash/31994923f58ae5b2d661b300bd439107-Abstract-Conference.html). Junke Wang et al. NeurIPS 2024.

<a id="ref-8"></a>[8] [High-Quality Joint Image and Video Tokenization with Causal VAE](https://proceedings.iclr.cc/paper_files/paper/2025/hash/03df5246cc78af497940338dd3eacbaa-Abstract-Conference.html). Dawit Mureja Argaw et al. ICLR 2025.

<a id="ref-9"></a>[9] [Image and Video Tokenization with Binary Spherical Quantization](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e25198b6a75f74277ee3a2bd4165d9ef-Abstract-Conference.html). Yue Zhao, Yuanjun Xiong, Philipp Krähenbühl. ICLR 2025.

<a id="ref-10"></a>[10] [HART: Efficient Visual Generation with Hybrid Autoregressive Transformer](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ab4e1e704c68b0f476c265996f08d283-Abstract-Conference.html). Haotian Tang et al. ICLR 2025.

<a id="ref-11"></a>[11] [Divot: Diffusion Powers Video Tokenizer for Comprehension and Generation](https://openaccess.thecvf.com/content/CVPR2025/html/Ge_Divot_Diffusion_Powers_Video_Tokenizer_for_Comprehension_and_Generation_CVPR_2025_paper.html). Yuying Ge et al. CVPR 2025.

<a id="ref-12"></a>[12] [ElasticTok: Adaptive Tokenization for Image and Video](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5e6cec2a9520708381fe520246018e8b-Abstract-Conference.html). Wilson Yan et al. ICLR 2025.

<a id="ref-13"></a>[13] [LARP: Tokenizing Videos with a Learned Autoregressive Generative Prior](https://proceedings.iclr.cc/paper_files/paper/2025/hash/97c903fbf21a7d863af2015d8803ca8f-Abstract-Conference.html). Hanyu Wang et al. ICLR 2025 Oral.

<a id="ref-14"></a>[14] [Efficient Long Video Tokenization via Coordinate-based Patch Reconstruction](https://openaccess.thecvf.com/content/CVPR2025/html/Jang_Efficient_Long_Video_Tokenization_via_Coordinate-based_Patch_Reconstruction_CVPR_2025_paper.html). Huiwon Jang et al. CVPR 2025.

<a id="ref-15"></a>[15] [VidTwin: Video VAE with Decoupled Structure and Dynamics](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_VidTwin_Video_VAE_with_Decoupled_Structure_and_Dynamics_CVPR_2025_paper.html). Yuchi Wang et al. CVPR 2025.

<a id="ref-16"></a>[16] [TVC: Tokenized Video Compression with Ultra-Low Bit Rate](https://link.springer.com/article/10.1007/s44267-025-00098-7). Visual Intelligence, 2025.

<a id="ref-17"></a>[17] [InfoTok: Adaptive Discrete Video Tokenizer via Information-Theoretic Compression](https://proceedings.iclr.cc/paper_files/paper/2026/hash/432f048a844654ba981953491e6dc80e-Abstract-Conference.html). Haotian Ye et al. ICLR 2026 Oral.

<a id="ref-18"></a>[18] [AdapTok: Learning Adaptive and Temporally Causal Video Tokenization in a 1D Latent Space](https://openaccess.thecvf.com/content/CVPR2026/html/Li_AdapTok_Learning_Adaptive_and_Temporally_Causal_Video_Tokenization_in_a_CVPR_2026_paper.html). Yan Li et al. CVPR 2026.

<a id="ref-19"></a>[19] [NeRV-Diffusion: Diffuse Implicit Neural Representation for Video Synthesis](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1a17a06de88cf77f25cda0da91615a54-Abstract-Conference.html). Yixuan Ren et al. ICLR 2026.

<a id="ref-20"></a>[20] [Cosmos Tokenizer](https://research.nvidia.com/labs/cosmos-lab/cosmos-tokenizer/). NVIDIA Research. Official project and repository documentation, accessed 2026-08-30.

<a id="ref-21"></a>[21] HunyuanVideo: A Systematic Framework For Large Video Generation Model [![GitHub: Tencent-Hunyuan/HunyuanVideo](https://img.shields.io/github/stars/Tencent-Hunyuan/HunyuanVideo?style=social)](https://github.com/Tencent-Hunyuan/HunyuanVideo). Tencent Hunyuan. Author technical report and official repository, accessed 2026-08-30.

<a id="ref-22"></a>[22] [KVAE: Family of Tokenizers for Multimodal Generative Models](https://arxiv.org/abs/2608.05798). arXiv:2608.05798, preprint, 2026.

<a id="ref-23"></a>[23] [VidTok: A Versatile and Open-Source Video Tokenizer](https://arxiv.org/abs/2412.13061). Microsoft Research. arXiv preprint, 2024.

<a id="ref-24"></a>[24] [V-RAE: Rethinking Video Latent Spaces for Generation](https://arxiv.org/abs/2608.13556). Minghui Guo, Shengqiong Wu, Hao Fei. arXiv preprint, 2026.

<a id="ref-25"></a>[25] [VideoRAE: Taming Video Foundation Models for Generative Modeling via Representation Autoencoders](https://arxiv.org/abs/2607.14088). Zhihao Xie, Junfeng Wu, Xinting Hu, et al. arXiv preprint, 2026.
