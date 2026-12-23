# 动手实践与生成参数指南

三个实验分别检查视频压缩丢掉了哪些细节、推理参数怎样影响结果，以及一个小模型怎样学会运动。普通笔记本可以直接从实验三开始。要先看已有数据，可读[参数对照与失败分析](video-comparisons.md)。那组记录使用较小尺寸和独立组件脚本，不能直接用于估算下文 CUDA 示例的耗时。

实验前可先用[视频 Token 与显存计算器](../assets/token-calculator/index.html)判断哪些尺寸变化会增大注意力开销；进一步选工具见[工具生态](../resources/tools-and-ecosystem.md)。使用真人或公开发布前先查[安全与伦理](safety-watermarking-ethics.md)。

## 1. 硬件与环境

| 假设设备 | 建议从哪里开始 |
|---|---|
| 普通笔记本 CPU | 实验三，不下载任何权重 |
| T4（16 GB） | 可尝试小段 VAE 重建；整套生成可能仍会超显存 |
| 4090（24 GB） | 可尝试小型生成模型、CPU 卸载和 VAE 分块处理 |
| 80 GB 版本的 A100/H100 | 可以提高分辨率或帧数，但仍需记录实际峰值 |

显存取决于模型、帧数、尺寸、精度与实现。实验一、二需要有 CUDA 的 PyTorch、足够的内存和磁盘空间及模型权重下载权限。先按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择本机版本。仅做实验三只需 PyTorch。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "diffusers==0.35.1" transformers accelerate sentencepiece imageio imageio-ffmpeg
```

## 2. 先认识生成参数

| 设置 | 在红球例子里怎样理解 |
|---|---|
| 提示词（prompt） | 写明红球、向右滚、蓝盒与固定镜头。不只列物体名，还要写出它们怎样互动。 |
| 负向提示词 | 某些实现将它用作引导的对照条件，例如 `camera pan`；不是硬规则，不保证相关画面绝不出现。 |
| 随机种子（seed） | 对照时重新用同一个种子初始化随机数生成器，有助于共享随机起点。同一种子不保证跨设备、模型版本或全部实现逐像素相同。 |
| 采样步数与网络调用次数（NFE） | 步数是求解器更新表示的次数；一次更新可能用到多次网络计算。有条件和无条件分支也可能合成一次批量调用，报告计算量时写清计数方式。 |
| 帧数、帧率与分辨率 | 24 FPS 下 120 帧播放 5 秒。给同样的帧换播放帧率会改变播放速度，而不是让生成器多画新动作。 |

**无分类器引导（CFG）**常用同一模型分别预测“不给文字”和“给原提示词”的更新，再沿二者的差异放大条件影响。若模型预测速度，可写成：

```math
\hat v=v_{\mathrm{uncond}}+w\bigl(v_{\mathrm{cond}}-v_{\mathrm{uncond}}\bigr).
```

在这条写法中，$w=1$ 对应有条件预测，$w=0$ 对应无条件预测；具体接口可能在较小数值时直接关闭引导，或用负向提示词替代空条件。引导过低时模型可能漏掉“向右”，过高时也可能引入过饱和、变形或降低多样性。没有通用最佳值。[预训练章](generative-models/video-pretraining.md)介绍怎样训练这两个预测分支。

## 3. 实验一：压缩再重建

准备一段有权使用、含快速运动或小字的视频，保存为 `input.mp4`。示例提取前 9 帧、缩放到 480×720（宽 720、高 480），单独保存缩放结果作对照；否则容易误把缩放损失算到 VAE 上。以下用 CogVideoX-2B 的 VAE，不加载完整生成器。

```python
from itertools import islice

import imageio.v3 as iio
import numpy as np
import torch
from diffusers import AutoencoderKLCogVideoX
from diffusers.utils import export_to_video

frames = np.stack(list(islice(iio.imiter('input.mp4'), 9)))
assert len(frames) == 9 and frames.shape[-1] == 3, '需要至少 9 帧 RGB 视频'
x = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255
x = torch.nn.functional.interpolate(x, size=(480, 720), mode='bilinear', align_corners=False)
export_to_video(list(x.permute(0, 2, 3, 1).numpy()), 'input-resized.mp4', fps=8)
x = x.permute(1, 0, 2, 3).unsqueeze(0).to('cuda', torch.float16) * 2 - 1
vae = AutoencoderKLCogVideoX.from_pretrained('zai-org/CogVideoX-2b', revision='1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01', subfolder='vae', torch_dtype=torch.float16).to('cuda').eval()
vae.enable_tiling()
with torch.inference_mode():
    z = vae.encode(x).latent_dist.mode()
    y = vae.decode(z).sample
print('原始帧 / 模型输入 / 潜在表示:', frames.shape, x.shape, z.shape)
y = (y[0].float().clamp(-1, 1) + 1) / 2
export_to_video(list(y.permute(1, 2, 3, 0).cpu().numpy()), 'reconstruction.mp4', fps=8)
```

比较 `input-resized.mp4` 和 `reconstruction.mp4`：边缘、小字与快速运动有哪些变化？没有采样器参与，因此这里只检查编解码及文件导出，不评价生成能力。对很短片段，开头帧的处理方式会影响实际时间压缩比。

## 4. 实验二：只改一个生成参数

同一段文字、同一个种子，先比较 20 与 40 步，再固定 20 步比较引导强度 6 与 3。以下用 CogVideoX-2B；示例不是对特定显卡可运行性的承诺。卸载将一部分参数存到系统内存，通常以速度换显存。

```python
import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

pipe = CogVideoXPipeline.from_pretrained('zai-org/CogVideoX-2b', revision='1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01', torch_dtype=torch.float16)
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()
for steps, scale in [(20, 6.0), (40, 6.0), (20, 3.0)]:
    video = pipe(
        prompt='A red ball rolls right into a blue box. Static camera.',
        num_frames=49, num_inference_steps=steps, guidance_scale=scale,
        generator=torch.Generator(device='cpu').manual_seed(3407),
    ).frames[0]
    export_to_video(video, f'ball-{steps}-{scale}.mp4', fps=8)
```

给每段视频记录三件事：球是否向右滚、是否有可见证据表明它进盒、相机是否固定。如果球只在盒前消失，用“无法判断”而不是“是”。第一组仅供观察；要比较稳定性，再对多组相同种子配对重复，不能只挑最好的一条。

<a id="toy-flow"></a>

## 5. 实验三：在 CPU 上训练一个最小流匹配模型

每个样本是 8 帧二维坐标，第一帧在原点附近，之后向左或向右移动。网络只学坐标，不学画像素；把 8 帧坐标拼成一个向量后一起生成。保存代码为 `train_toy_flow.py`，运行 `python train_toy_flow.py`。生成的 CSV 每行记录一个坐标，可在电子表格里按样本画折线或散点。

```python
import csv
import torch
from torch import nn

torch.manual_seed(7)
torch.set_num_threads(1)
frames = 8
model = nn.Sequential(nn.Linear(2 * frames + 1, 64), nn.SiLU(),
                      nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2 * frames))
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
k = torch.linspace(0, 1, frames).view(1, frames)
for step in range(1000):
    direction = 2 * torch.randint(0, 2, (128, 1)) - 1
    speed = torch.rand(128, 1) * 0.4 + 0.8
    y = torch.rand(128, 1) * 0.2 - 0.1
    clean = torch.stack((direction * speed * k, y.expand(-1, frames)), dim=-1).flatten(1)
    noise = torch.randn_like(clean)
    s = torch.rand(len(clean), 1)
    mixed = (1 - s) * noise + s * clean
    prediction = model(torch.cat((mixed, s), dim=1))
    loss = (prediction - (clean - noise)).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 200 == 0:
        print(step, round(loss.item(), 4))

with torch.inference_mode():
    start = torch.randn(24, 2 * frames)
    result = start.clone()
    for step in range(32):
        s = torch.full((len(result), 1), step / 32)
        result += model(torch.cat((result, s), dim=1)) / 32
with open('trajectories.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['phase', 'sample', 'frame', 'x', 'y'])
    for phase, tensor in [('noise', start), ('generated', result)]:
        for i, track in enumerate(tensor.reshape(-1, frames, 2).tolist()):
            for j, (x, y) in enumerate(track):
                writer.writerow([phase, i, j, x, y])
```

对照 `noise` 和 `generated`，看看不规则点列是否变成近似线段、样本是否覆盖左右两个方向。再固定 `start`，试着只改采样步数：循环次数、时间比例与更新步长要一起改。不要用这项实验预测真实视频模型的速度或质量。

<a id="results"></a>

### 流匹配采样记录与逐帧分析

[交互回放](../assets/handbook/flow.html)展示了这段程序在 CPU 上的一次运行。每条线有 8 个点，从左到右是帧序号，高度表示水平坐标 x，前后错开以分隔 24 个样本。橙线是从 0 开始编号的样本 4。拖动滑块改变求解步，所有帧一起更新。图上省略了 y，无法据此判断上下抖动。

净位移只比较起终点。严格单调性要求每相邻两帧的位移同号，两者衡量不同的运动属性。

| Euler 更新次数 | 终点在右 | 全程向右 | 全程向左 |
| --- | ---: | ---: | ---: |
| 0 | 16 | 0 | 0 |
| 16 | 15 | 0 | 0 |
| 32 | 12 | 4 | 1 |

末步有 19 条未通过严格单调检查。哪怕很小的反向抖动也会被判失败。把反向容差改成 0.02，再报告结果变化，并解释这个阈值对应的坐标尺度。训练样本的总路程为 0.8 到 1.2。

在实验三末尾加上以下代码，核对末步。回放数据按四位小数存储，比较时采用相同精度。

```python
x = (result.reshape(24, 8, 2)[:, :, 0] * 10000).round().int()
dx = x.diff(dim=1)
print((x[:, -1] > x[:, 0]).sum(), (dx > 0).all(1).sum(), (dx < 0).all(1).sum())
```

本次环境为 Python 3.12.4、PyTorch 2.6.0.dev20241024，单线程，种子 7。运行仓库中的 `python scripts/flow_demo.py` 可重新生成[回放数据](../assets/handbook/tracks.js)。不同版本可能改变具体数值。这里的 16 步是同一次 32 步求解的中间状态，不能用来比较两种步数预算下的最终质量。

## 6. 遇到问题时

- **显存不足**：确认权重版本与其他进程占用；先关闭生成实验跑 VAE 例子，或转用 CPU 小实验。换帧数、分辨率时先检查模型支持的规格。
- **权重下载失败**：核对官方模型页、磁盘空间和许可；如果要求登录或接受条款，按官方页面操作。
- **画面不对**：先分清输入不符、压缩损失、生成不遵循还是播放参数错误；不要一次重配所有设置。

继续读[开放模型的选择与复现](../resources/open-models.md)与[视频生成评测](evaluation.md)。展示真人素材前先检查授权、隐私和肖像同意，并明确标示合成内容；来源凭证并不证明画面描述的事件真实发生，参见[应用风险](applications.md)与[系统安全说明](foundation-models.md)。
