> 最新：Pins数据源和身份分类评价已完成，请看 IDENTITY_RESULT_README.md；下面保留此前阶段记录。

> 最新首批30张结果见 BATCH30_README.md；以下为此前单图/工程记录。

# 当前结果已生成

请先阅读 FIRST_RESULT_README.md，打开 outputs/FIRST_RESULT.png。以下为工程说明。

# FALCO 本地复现交付说明

## 工作目标
采用 CVPR 2023 的 FALCO 对 CelebA-HQ 人脸匿名化。主产出是匿名图、潜变量、参数和可复现流程，不是从零训练的新生成器。

## 文件入口
- `scripts/preflight.py`：检查依赖、GPU 和权重，并写入 `outputs/preflight.json`。
- `scripts/download_weights.py`：并行、分块下载官方归档，校验官方 SHA256 后安全解包。
- `scripts/run_smoke.py`：单图小规模流程验证。
- `run_local.ps1`：Windows 运行入口，前置条件不齐会停止。
- `scripts/check_portable_ops.py`：便携算子的数值梯度检查。
- `logs/`：下载和运行日志。
- `outputs/`：环境检查、实验图片、配置和结果。
- `doc/FALCO_CVPR2023.pdf`：论文（如下载成功）。
- `README.md` / `doc/datasets.md`：上游官方说明。

## 运行
在本目录 PowerShell 中执行：

```powershell
.venv\Scripts\python.exe scripts/preflight.py
.\run_local.ps1 -Pool 16 -Steps 50 -Margin 0
```

## 验证实验的边界
输入是 NullFace 官方仓库公开示例中的 CelebA-HQ 00080，来源记录在 `datasets/smoke/source.json`。
小规模验证使用小候选池；原图直接按已有对齐处理，不执行额外的人脸关键点重对齐。仍使用官方 e4e、StyleGAN2、FaRL、ArcFace 和第 3–7 层潜变量优化策略。
为适配 8GB 游戏本，固定网络不计算权重梯度，匿名优化使用混合精度。
这不是论文完整复现结果，不可把单图身份相似度写成身份识别准确率，不可据此声称优于其他方法。
身份相似度使用参与优化的 ArcFace，仅是调试指标；正式隐私评价需独立识别器。
表情一致率尚需接入全组统一表情模型，不能用 FaRL 属性损失代替该指标。

## 对源码的兼容调整
1. `lib/aux.py` 改名 `lib/falco_aux.py`，避开 Windows 保留文件名。
2. e4e 的 fused activation 与 upfirdn 改用可微 PyTorch 实现，避免导入时要求 nvcc/MSVC。
3. 固定生成器/FaRL 网络权重，只保留对输入及潜变量的梯度。
4. FaRL 直接构造相同 ViT-B/16 架构并加载官方 FaRL 视觉权重，避免重复下载 CLIP 基础权重；检查视觉权重是否完整。

## 后续正式实验
固定验证/测试样本编号；按官方流程准备完整标注；扩大候选池；固定种子并比较少量身份 margin 设置；交给统一身份和表情评价脚本；统计失败样本、耗时和显存。
正式结果应区分原图、对齐图、反演重建图和匿名图。

## 来源
- 官方：https://github.com/chi0tzp/FALCO
- 个人 Fork：https://github.com/ZidengLin/FALCO
- 上游版本：1cbf5f90ffc8de1ac1bafb287a2c1a9882bf798a
- 权重哈希和 URL：`lib/config.py`
- 样本：https://github.com/hanweikung/nullface

原始模型与样本属于第三方资源，最终报告需声明来源与 AI 辅助工作。外部下载失败和缺失项以 preflight、下载状态及日志为准，不能视为模型验证已通过。

