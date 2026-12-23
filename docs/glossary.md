# 全书术语与符号速查表

读到不懂的词时，可以先看一句话解释，再去专题查公式和限制。不必按顺序背术语。

## 1. 常见符号

| 符号 | 常见含义 | 阅读时留意 |
|---|---|---|
| $x, z$ | 视频、内部表示 | 有的章节用 $z$ 表示初始噪声或随机潜变量 |
| $c, a$ | 条件、动作 | 文字条件不等于会改变环境状态的动作 |
| $k$ | 视频帧或时间块的编号 | 有的章节改用 $t$ 或其他字母 |
| $\tau, s$ | 噪声时间、流匹配生成进度 | 看清端点是噪声还是数据；也不是采样步数 |
| $N$ | 数量，例如 token 数或候选数 | 以公式附近的定义为准 |
| NFE、FPS | 网络调用次数、每秒帧数 | 播放 FPS 与生成吞吐量要分开 |

## 2. 从基础到进阶的术语

| 常用中文 | 英文或缩写 | 一句话解释 | 深入阅读 |
|---|---|---|---|
| 像素、帧率、张量 | Pixel, FPS, tensor | 像素是画面上的小格；帧率是每秒播放的帧数；张量是组织这些数字的多维数组。 | [基础知识](fundamentals-primer.md) |
| 潜在表示 | Latent representation | 编码器产出的内部表示；潜空间是这些表示所在的空间，不是单个表示。 | [视频表示](generative-models/video-tokenizers.md) |
| 视频编码器、三维变分自编码器 | Tokenizer, 3D VAE | 前者把视频映射为生成器可用的表示；后者是可用来实现连续表示的一类模型。 | [视频表示](generative-models/video-tokenizers.md) |
| Token、图像块 | Token, patch | Token 是处理单元；一个图像块可转换成连续向量，并不一定是离散编号。 | [Video DiT](generative-models/video-dit-backbones.md) |
| 码流 | Bitstream | 可交给解码器读取的比特序列；仅知道张量形状不能推出实际码率。 | [编码与码率](generative-models/video-tokenizers.md) |
| 扩散 | Diffusion | 先定义如何加噪，再学习如何从带噪样本中恢复生成所需的信息。 | [视频扩散](generative-models/diffusion-models.md) |
| 流匹配 | Flow Matching | 学习生成路径上的速度场，让噪声样本逐步向数据分布移动。 | [流匹配](generative-models/flow-consistency-models.md) |
| Rectified Flow | RF | 一类使用直线条件路径的生成方法；不保证网络实际生成轨迹是直线。 | [流匹配](generative-models/flow-consistency-models.md) |
| 自回归；掩码生成 | AR; masked generation | 前者根据先前生成的内容继续；后者通常反复补全被遮住的位置。 | [自回归](generative-models/autoregressive-generation.md) · [掩码生成](generative-models/masked-generation.md) |
| 无分类器引导 | CFG | 沿有条件与无条件预测的差异加强引导。 | [生成参数](hands-on-lab.md) |
| 采样器、求解器、网络调用次数 | Sampler, solver, NFE | 求解器规定怎样计算更新；NFE 统计为这些更新调用预测函数的次数。 | [视频扩散](generative-models/diffusion-models.md) |
| 蒸馏 | Distillation | 用教师模型提供学习信号来训练学生，例如减少采样调用。 | [蒸馏](generative-models/inference-acceleration/distillation.md) |
| 时空注意力、旋转位置编码 | Attention, 3D RoPE | 注意力让位置间交换信息；位置编码让网络区分它们在何时何地。 | [Video DiT](generative-models/video-dit-backbones.md) |
| 视频 DiT | Video Diffusion Transformer | 使用 Transformer 处理视频表示的生成骨干，也可搭配流匹配目标。 | [Video DiT](generative-models/video-dit-backbones.md) |
| 预训练、后训练、监督微调 | Pretraining, post-training, SFT | 前者学通用能力；后训练进一步改变已有模型的行为；监督微调是其中一种方法。 | [预训练](generative-models/video-pretraining.md) · [后训练](generative-models/video-post-training-alignment.md) |
| 偏好优化、强化学习、低秩适配 | DPO, RL, LoRA | DPO 可使用成对偏好；强化学习按回报改进策略；LoRA 用少量附加参数调整模型。 | [后训练](generative-models/video-post-training-alignment.md) · [开放模型](../resources/open-models.md) |
| 模型权重；训练保存点 | Weights; checkpoint | 权重是模型学习到的参数；训练保存点也可能包含优化器状态等续训信息。 | [系统组成](foundation-models.md) |
| 文生视频、图生视频、视频到视频 | T2V, I2V, V2V | 按文字、图像或已有视频作为主要条件区分任务。 | [任务分类](taxonomy.md) |
| 相机和轨迹控制、原生音视频 | Camera/trajectory control, joint AV | 指定镜头或主体怎样移动；原生联合生成让画面和声音在生成阶段相互影响。 | [可控生成](tasks/controllable-video-generation.md) · [音视频生成](tasks/native-audio-video-generation.md) |
| 长视频；因果与流式生成 | Long video; causal/streaming generation | 长视频关注持续时长；因果访问限制能看的信息，流式则关注何时向用户持续发出结果。 | [长视频](generative-models/long-video-generation.md) · [流式](generative-models/causal-streaming-generation.md) |
| 键值缓存、首帧延迟 | KV cache, TTFF | 缓存用来复用已计算的注意力键和值；首帧延迟是从请求到第一个可用视频帧的等待时间。 | [流式](generative-models/causal-streaming-generation.md) |
| 世界模型、联合嵌入预测架构 | World Model, JEPA | 世界模型预测任务相关的未来；JEPA 在特征空间预测，不必生成像素。 | [世界模型](world-models.md) · [JEPA](jepa.md) |
| 世界—动作模型、多步展开 | WAM, rollout | WAM 联系未来预测与动作选择；多步展开是反复使用模型向未来推演。 | [WAM](world-action-model.md) |
| 反事实测试 | Counterfactual test | 例如固定同一初始状态，只改变动作，检查后续结果是否按预期改变。 | [世界模型评测](evaluation/world-models.md) |
| 重建与分布指标、评测套件 | PSNR, SSIM, FVD, VBench | 前两者与参考画面比较；FVD 比较视频特征分布；VBench 从多个维度衡量生成结果。 | [视频评测](evaluation.md) |

| 文本编码与提示词改写 | CLIP, T5, Prompt Rewriter | 前两者可为文字提供向量；改写器改变送入编码器的文本。 | [文本条件](generative-models/text-conditioning.md) |
| 上下文低秩适配 | IC-LoRA | 用低秩参数更新配合参考—目标上下文。 | [微调与适配](generative-models/video-finetuning-adaptation.md) |
| 统一多模态、混合 Transformer | Unified Multimodal, MoT | 可共享界面、表示或模型；MoT 的共享层和模态分路需要按实现判断。 | [统一多模态](generative-models/unified-multimodal-video.md) |
| 水印、来源凭证 | Watermark, C2PA | 水印是可检测信号；来源凭证携带制作或编辑声明，不检验事件真假。 | [安全与伦理](safety-watermarking-ethics.md) |
| 视频编码与工作流 | H.264, FFmpeg, ComfyUI | 分别是编码方式、媒体处理工具和节点式工作流工具。 | [工具生态](../resources/tools-and-ecosystem.md) |
| 视频计算量估算 | Token calculator | 对照尺寸、帧数和分块参数，区分张量大小、注意力规模和峰值显存。 | [交互计算器](../assets/token-calculator/index.html) |

工程文档中的 **manifest** 通常是样本或运行清单；**provenance** 是来源与处理记录；**backpressure** 指下游来不及处理时的减速或排队机制；**soak test** 是长时间稳定性测试；**harness** 是评测框架；**guardrail** 是安全防护；数据治理中的 **tombstone** 是保留下来的删除记录，不是原素材。

## 3. 本手册用到的编号

这些编号是查表工具，不是行业标准，也不要求初学者记忆。

| 编号 | 去哪里查 |
|---|---|
| C1–C9：系统展示了什么能力 | [能力表](foundation-model-capabilities.md#capability-cross-table-index) |
| L0–L7：实验支持哪类行为 | [评测总览](evaluation.md) |
| WM0–WM6：怎样报告世界模型 | [报告协议](evaluation/world-models.md) |
| M0–M7：系统建设里程碑 | [基础模型系统](foundation-models.md) |
| R0–R4：发布内容的完整度 | [开放模型](../resources/open-models.md) |
