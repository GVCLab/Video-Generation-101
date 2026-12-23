# 模型、数据与代码发布核验

2026-12-22 以匿名请求读取 Hugging Face 与 GitHub 的公共 API。共检查 **12 个模型、12 个数据集、9 个代码仓库**，获得 31 份目录或仓库信息，另有两个入口未能读取。选取依据是本手册涉及的代表模型、当前数据章列出的 Hugging Face 数据集及相关实现。未覆盖所有平台和版本。

**如何使用这张表**　先点版本号核对目录，再查实际要用的文件、下载条件和推理代码。只有 [CogVideoX-2B](../docs/generative-models/cogvideox-implementation.md) 的本次运行所需文件逐一下载和校验。其他行只反映元数据。文件数量包含说明、配置和分片，不表示模型数量、样本数量或可直接运行的组合数。

## 1. 模型权重与组件

| 模型 | 版本 | gated | 文件总数 | 选定后缀计数 |
|---|---|---|---:|---|
| [zai-org/CogVideoX-2b](https://huggingface.co/zai-org/CogVideoX-2b) | [1137dacf](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01) | False | 19 | 9 json, 4 safetensors |
| [zai-org/CogVideoX1.5-5B](https://huggingface.co/zai-org/CogVideoX1.5-5B) | [fdc5267c](https://huggingface.co/zai-org/CogVideoX1.5-5B/tree/fdc5267c90b5c06492985b966e43aae984e189e0) | False | 23 | 10 json, 8 safetensors |
| [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | [921dbaf3](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e) | False | 23 | 6 json, 2 pth, 3 safetensors |
| [Wan-AI/Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B) | [c8c270b1](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B/tree/c8c270b13ee05bfa474194ac9fb07a5868a97cea) | False | 32 | 8 json, 2 pth, 12 safetensors |
| [tencent/HunyuanVideo-1.5](https://huggingface.co/tencent/HunyuanVideo-1.5) | [9b49404b](https://huggingface.co/tencent/HunyuanVideo-1.5/tree/9b49404b3f5df2a8f0b31df27a0c7ab872e7b038) | False | 46 | 16 json, 14 safetensors |
| [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | [69ecadd4](https://huggingface.co/Lightricks/LTX-2.5/tree/69ecadd4932572caf956135d41cbcdbd697aa442) | auto | 17 | 14 safetensors |
| [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) | [c1521179](https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9) | False | 11 | 8 safetensors |
| [tencent/Hy-Nomas](https://huggingface.co/tencent/Hy-Nomas) | [c01402b6](https://huggingface.co/tencent/Hy-Nomas/tree/c01402b66c18dd8fe2b6c0b9977768e2e7bcdc07) | False | 47 | 12 json, 1 pt, 25 safetensors |
| [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) | [5d05d01b](https://huggingface.co/GensPI/Vidu-S3/tree/5d05d01b66e3b75620781a2152bafa1824c0dd00) | False | 218 | 39 json, 159 safetensors |
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | [12253298](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) | False | 280 | 76 json, 14 mp4, 104 safetensors |
| `genmo/mochi-1-preview` | [HTTP 401](https://huggingface.co/api/models/genmo/mochi-1-preview) | — | — | 未能读取目录 |
| [OpenMOSS-Team/MOVA-360p](https://huggingface.co/OpenMOSS-Team/MOVA-360p) | [eab4aa91](https://huggingface.co/OpenMOSS-Team/MOVA-360p/tree/eab4aa91d6d5eb515e259a0c8533c90062b117a5) | False | 30 | 15 json, 13 safetensors |

- **模型版本影响访问方式。** LTX-2.5 与 LTX-2.3 的接口分别返回 auto 和 False。使用旧版缓存成功，不能证明另一位用户能直接取得新版所需的所有组件。分别核对主权重、文本编码器、升采样器和适配器。
- **权重分片不能混用。** Wan2.2 的 TI2V-5B 与 T2V-A14B 分开登记。复现时同时固定模型 ID、revision、索引与调度器配置；不要把目录中所有 safetensors 一律加进显存预算。
- **历史链接保留状态。** Mochi 的被测模型路径返回 401，原 GitHub 仓库 API 返回 404。仅凭这些响应无法区分改名、访问条件变化和停止发布。保留[原方法说明](open-models.md#ref-16)供查阅。

## 2. 数据发布粒度

| 数据集 | 版本 | gated | 文件总数 | 选定后缀计数 |
|---|---|---|---:|---|
| [HuggingFaceFV/finevideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) | [84c74091](https://huggingface.co/datasets/HuggingFaceFV/finevideo/tree/84c74091e1c6ee7a5dffabfafb5c9033e4718883) | auto | 1,363 | 1357 parquet |
| [Koala-36M/Koala-36M-v1](https://huggingface.co/datasets/Koala-36M/Koala-36M-v1) | [d22de7a8](https://huggingface.co/datasets/Koala-36M/Koala-36M-v1/tree/d22de7a8906c9555a51ea59fb503d88726d5bda3) | False | 11 | 10 csv |
| [OpenGVLab/InternVid](https://huggingface.co/datasets/OpenGVLab/InternVid) | [8f8e0138](https://huggingface.co/datasets/OpenGVLab/InternVid/tree/8f8e0138bd89103a914e8c97ae124ab0c4a78fcf) | auto | 7 | 4 jsonl |
| [SpatialVID/SpatialVID](https://huggingface.co/datasets/SpatialVID/SpatialVID) | [a4a8c614](https://huggingface.co/datasets/SpatialVID/SpatialVID/tree/a4a8c614ac805315be11fac72c27cf2451c51055) | auto | 1,093 | 1 csv |
| [TencentARC/MiraData](https://huggingface.co/datasets/TencentARC/MiraData) | [c7c6c759](https://huggingface.co/datasets/TencentARC/MiraData/tree/c7c6c759cd8d3401abfb21f38803ad737e2023b8) | False | 6 | 4 csv |
| [TimingYang/ViMix-14M](https://huggingface.co/datasets/TimingYang/ViMix-14M) | [b4c3bec6](https://huggingface.co/datasets/TimingYang/ViMix-14M/tree/b4c3bec6e4a6519913ec4c959e7689d12871cdf4) | False | 4 | 2 json |
| [WenhaoWang/VideoUFO](https://huggingface.co/datasets/WenhaoWang/VideoUFO) | [68342583](https://huggingface.co/datasets/WenhaoWang/VideoUFO/tree/683425832ad5b35d57d213963ecec18d5b689652) | False | 302 | 1 csv, 93 parquet, 200 tar |
| [agibot-world/AgiBotWorld-Beta](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta) | [2252b3fd](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta/tree/2252b3fdc88dc67fa5d5e4b771e1b86f5e71c278) | auto | 1,400 | 217 json, 1181 tar |
| [facebook/action100m-preview](https://huggingface.co/datasets/facebook/action100m-preview) | [128d3edb](https://huggingface.co/datasets/facebook/action100m-preview/tree/128d3edb9449334f89e65c806b16f35279ee50c9) | False | 122 | 120 parquet |
| [laion/BVD-V-55M](https://huggingface.co/datasets/laion/BVD-V-55M) | [f2267ba7](https://huggingface.co/datasets/laion/BVD-V-55M/tree/f2267ba7e42a524b5ab5249aa66189a1f6516fe1) | manual | 7,127 | 7125 tar |
| [wangyunnan/SceneScribe-1M](https://huggingface.co/datasets/wangyunnan/SceneScribe-1M) | [e3726f1c](https://huggingface.co/datasets/wangyunnan/SceneScribe-1M/tree/e3726f1c99b1eb0d79f1edae14f0d5a08911b458) | False | 2 | 无命中 |
| [x-humanoid-robomind/RoboMIND](https://huggingface.co/datasets/x-humanoid-robomind/RoboMIND) | [e7ffe31d](https://huggingface.co/datasets/x-humanoid-robomind/RoboMIND/tree/e7ffe31d1fe983a42c3d7b79d192f554fc05b86e) | auto | 3,081 | 1 csv, 6 json, 1 zip |

先问“能够取到哪一层数据”。索引、描述、媒体、派生标注的获取路径可能不同。

- **SceneScribe-1M** 的该版本仅列 README.md 和 .gitattributes。论文中的样本规模不能填进本地已取得样本数。
- **ViMix-14M** 的两个 JSON 文件分别为 ViMix-14M.json 和 ViMix-14M_subset100.json。先检验记录结构、定位方式和可解码率，再决定使用范围。
- **VideoUFO** 同时出现表格和 TAR 分片。应按样本 ID 核对两边是否一一匹配。**FineVideo** 使用 Parquet，后缀不足以判断媒体是二进制列还是外部路径。
- **gated** 原样保留接口值。False 表示该仓库当前未标记访问门槛，auto 和 manual 表示不同的申请流程。该字段不能替代对每种素材用途的核对。详见[数据来源与处理](datasets.md)。

## 3. 代码仓库

| 仓库 | 匿名 API 读取结果 |
|---|---|
| [zai-org/CogVideo](https://github.com/zai-org/CogVideo) | 默认分支 main，未归档 |
| [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2) | 默认分支 main，未归档 |
| [Tencent-Hunyuan/HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5) | 默认分支 main，未归档 |
| [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2) | 默认分支 main，未归档 |
| [NJU-PCALab/OpenVid-1M](https://github.com/NJU-PCALab/OpenVid-1M) | 默认分支 main，未归档 |
| [NVlabs/Sana](https://github.com/NVlabs/Sana) | 默认分支 main，未归档 |
| [OpenMOSS/MOVA](https://github.com/OpenMOSS/MOVA) | 默认分支 main，未归档 |
| [hao-ai-lab/FastVideo](https://github.com/hao-ai-lab/FastVideo) | 默认分支 main，未归档 |
| [genmoai/mochi](https://github.com/genmoai/mochi) | API 返回 404 |

GitHub 行只检查仓库是否可见、默认分支和归档字段。它们不证明训练脚本完备、权重链接有效或依赖仍能安装。运行实验还应单独固定代码提交。

## 4. 重做核验

下载[当次原始字段摘要](../assets/repro/catalog.json)与[查询脚本](../assets/repro/catalog.py)。在仓库根目录运行以下命令，将新结果保存在另一文件中。比较 requested、id、revision、gated、files 和 extensions 时先排除网络错误。数据集列表从数据章提取，新增条目会改变下次覆盖范围。

```bash
python assets/repro/catalog.py > catalog-new.json
```

只需 Python 标准库。脚本不读取用户令牌，也不下载模型权重与媒体。
