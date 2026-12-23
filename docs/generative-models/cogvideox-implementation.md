# CogVideoX-2B 实现剖析：从提示词到 MP4

**先看一条推理请求实际经过的对象。** 分词器把句子变成整数，T5 将整数编码为上下文向量，视频 Transformer 反复更新一段带噪的潜变量，VAE 解码器把潜变量恢复成 RGB，最后 FFmpeg 决定播放帧率与文件编码。文生视频从噪声开始，无需先把一段真实视频送入 VAE 编码器。要测重建损失时才需要那条路径。

本例使用 [CogVideoX-2B 权重](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01)和 Diffusers 0.35.1 的独立组件。在 36 GB Apple M3 Pro 上选择 **320×192、17 帧、8 fps** 运行，以便在同一个设备上比较多个设置。这个缩小的规格偏离配置中的 720×480、49 帧，生成质量不能直接与论文样例比较。

[运行记录](../../assets/repro/logs/generation.json) · [离线核对脚本](../../assets/repro/verify.py) · [权重清单](../../assets/repro/weights.json)

## 1. 如何从配置推回张量形状

同一模型的论文、模型卡、库默认值和具体权重配置可能有差异。一个实际例子是[论文表 5](https://arxiv.org/pdf/2408.06072#page=16)为 2B 列出 32 个注意力头，而这份[权重的配置](https://huggingface.co/zai-org/CogVideoX-2b/blob/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01/transformer/config.json)写的是 30 个头、每头 64 维，30×64 与实际主干宽度 1,920 对应。以下按运行版本计算，未推断差异的成因。

| 对象 | 本次形状或数值 | 如何核对 |
|---|---|---|
| 正负文本 token ID | [2, 226] | 空串在前，正提示在后，补到固定长度 |
| T5 输出 | [2, 226, 4096] | 每个文本位置保留一个向量 |
| 初始视频潜变量 | [1, 5, 16, 24, 40] | 顺序为批、时间、通道、高、宽 |
| 合批引导时的潜变量 | [2, 5, 16, 24, 40] | 复制同一个视频状态，配对两种文本条件 |
| 空间分块后的视觉序列 | [2, 1200, 1920] | 每个时间位置 12×20 块，共 5 个时间位置 |
| 联合序列 | [2, 1426, 1920] | 文本 226 加视频 1,200，共 30 层 Transformer |
| 最后一次视觉投影 | [2, 1200, 64] | 每块还原 2×2×16 个标量 |
| 反分块、合并引导 | [1, 5, 16, 24, 40] | 每一步都回到原视频状态的布局 |
| 解码器输入 | [1, 16, 5, 24, 40] | 时间与通道交换，撤销潜变量缩放 |
| 解码输出 | [1, 3, 17, 192, 320] | 裁到 [-1,1]，换成逐帧 RGB 字节交给 FFmpeg |

表中 T5、初始潜变量、联合序列、投影和解码输出由脚本记录，其余按算子推导。串行运行引导时，每次主干看到的批量为 1。脚本统计到的主干参数为 1,693,783,872 个。模型名中的 2B 不能用来推算整套文本编码器、主干与 VAE 的驻留内存。

### 为什么 17 帧只剩 5 个时间位置？

第一帧单独保留，后面每 4 帧对应一个位置。空间先由 VAE 每轴缩小 8 倍，再由主干每轴分成 2 像素的块。因此时间长度为 1+16/4，视觉序列长度为 5×12×20。相同公式用在 49 帧、720×480 上得到 13×30×45 = 17,550 个视觉 token。**变短的序列改变了模型要处理的时空范围**，不能把两组耗时差解释成算法加速。

位置编码也依赖这三个轴。本次直接在 MPS 上搬运默认正弦位置缓存时遇到 float64 不支持的错误。运行脚本先在 CPU 按 24、40、17 调用原模块的位置编码函数，转为 FP16 后再传输，并把缓存对应的尺寸同步到模块。这里依赖该版本的非学习式位置编码和私有接口，不可直接移植到学习式位置表或采用时间分块的 1.5 版本。参见[分块与位置编码实现](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/embeddings.py#L633-L770)。

## 2. 提示词在哪里影响视频？

本次实际传入的英文文本如下，负条件是空字符串，没有提示词改写。

> A bright red ball rolls from left to right into a blue box on a wooden table. Static camera, close-up, soft daylight.

1. [分词与 T5](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/cogvideo/pipeline_cogvideox.py#L210-L239) 使用定长 226，长文本会截断。脚本将空串和正提示一次送入同一编码器，保存两条 ID。空串仍有特殊 token 与填充，不能随意替换成全零向量。
2. 文本从 4,096 维投影到 1,920 维。每个视频时间位置独立做二维分块，随后展平并连接到文本后面。
3. [联合注意力](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/attention_processor.py#L2275-L2343)读取拼接后的序列，视频位置可以从文本位置取信息。这里的两个模态处在**序列轴**，两条引导分支处在**批量轴**。一个样本里的红球不会通过这个注意力算子读到另一个批量样本的提示。
4. [归一化与门控](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/normalization.py#L449-L470)从时间嵌入生成两组平移、缩放和门控量，分别调制视频与文本。主干最后只把视频位置投影并还原为潜变量布局。[模块源码](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/transformers/cogvideox_transformer_3d.py#L460-L535)

若球和盒子都出现，却没有发生进入动作，先从记录核对关系词是否被截断，再做交换主客体或方向的对照。仅凭成片无法定位是文本表征、运动先验还是迭代过程出了问题。

## 3. 跟踪一次采样更新

[调度器配置](https://huggingface.co/zai-org/CogVideoX-2b/blob/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01/scheduler/scheduler_config.json)指定 CogVideoXDDIMScheduler、1,000 个训练时间位置、trailing 间隔和 v_prediction。这里的 v 是扩散参数化。它和[直线流匹配示例](../hands-on-lab.md#toy-flow)中的常速度目标有不同定义。

设 a 为当前累计 alpha，b 为调度器用于前一时刻的累计 alpha，x 为当前带噪表示。按[实现](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/schedulers/scheduling_ddim_cogvideox.py#L365-L405)，先组合空条件和文本预测，再估计干净潜变量，最后更新整个视频。

```math
v=v_\varnothing+w(v_c-v_\varnothing),\qquad
\widehat{x}_0=\sqrt{a}\,x-\sqrt{1-a}\,v
```

```math
r=\sqrt{\frac{1-b}{1-a}},\qquad
x_{\mathrm{prev}}=r x+(\sqrt{b}-r\sqrt{a})\widehat{x}_0.
```

10 步时间表为 999、899、799、699、599、499、399、299、199、99。20 步时在相邻位置间插入更细的更新，第二个时间位置为 949，最后为 49。时间位置 999 并不对应视频的某一帧，它控制整组 5 个潜在时间位置的噪声水平。

```python
# cond 的顺序是空文本、正提示。predict 使用相同的时间步 t。
a_empty, b_text = predict(torch.cat([latents] * 2), cond, t).chunk(2)
v = a_empty + scale * (b_text - a_empty)
latents = scheduler.step(v, t, latents, return_dict=False)[0].to(dtype)
```

这里循环更新视频状态，参数保持不变。若将两个条件分开发送，10 步会发生 20 次主干前向。合批只调用 10 次，仍然计算 20 个条件样本。两种实现的算子形状不同，有限精度下可能出现差异。报告时应同时给出步数、前向调用数和每次批量。

## 4. 从潜变量到播放器

视频轴从第二维移到第三维，除以[配置中的缩放因子](https://huggingface.co/zai-org/CogVideoX-2b/blob/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01/vae/config.json) 1.15258426，再用 FP32 VAE 解码。只做同一个 VAE 的编码与重建时，直接把后验众数送回解码器即可。采样状态和编码器原生输出采用不同数值尺度，不要给直接重建路径额外除一次缩放因子。

FFmpeg 接收 17 帧 RGB，按 8 fps 编码为 H.264、yuv420p、CRF 12。文件时长为 17/8 = 2.125 秒，首尾帧时间戳相差 16/8 = 2 秒。导出时把帧率改成 16 会缩短播放时间，网络没有多生成任何动作细节。

## 5. 离线核对执行记录

在仓库根目录使用 Python 3 执行以下命令。只读取 JSON 文件，无需显卡、联网或加载模型。

```bash
python3 assets/repro/verify.py
```

[检查脚本](../../assets/repro/verify.py)从五组记录中读取采样步数，重算时间表，核对主干调用次数、输入输出形状及重复运行的摘要。它还检查双进程训练恢复的逐步记录。摘要比对只能确认已记录的数值是否一致。

本次固定版本的 14 个文件合计 13,775,527,819 字节。[权重清单](../../assets/repro/weights.json)保存逐文件大小和 SHA-256，[依赖版本](../../assets/repro/requirements.txt)记录实验环境。已有权重时可用 `python3 assets/repro/weights.py 模型目录` 逐个核对本地文件，该命令需要 Python 3.11 或更新版本。

## 6. 先排查哪一层

| 现象 | 先比较什么 | 不能直接下的结论 |
|---|---|---|
| 两个种子的结果看起来完全一样 | 初始噪声摘要、缓存键、输出文件名 | 模型没有随机性 |
| 所有输出都灰或饱和 | VAE 尺度、通道顺序、解码前非有限值、归一化范围 | 提示词写错 |
| 按相同步数运行但耗时不同 | CFG 分支、实际前向次数、每次批量、同步计时和预热 | 少调用一定更快 |
| 球在盒子附近消失 | 逐帧观察遮挡、接触与重新出现 | 球已进入盒内 |

继续查[参数对照与失败分析](../video-comparisons.md)、[训练工程](video-training-engineering.md)、[公开资源核验](../../resources/release-audit.md)。
