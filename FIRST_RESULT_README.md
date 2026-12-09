> 最新首批30张结果见 BATCH30_README.md；以下为此前单图/工程记录。

# 首张 FALCO 匿名图：先看这里

本轮已完成：GPU 环境、官方权重校验、两组真实匿名化运行。

先打开 `outputs/FIRST_RESULT.png`。左：原图；中：margin=0；右：margin=0.5。
所有匿名图由本地 FALCO 核心流程计算，未使用生图模型打样。

## 初步结论
- A 的脸部身份特征变化明显，但嘴从闭合变成张开，视线也有变化，表情保留不足。
- B 的嘴部更接近原图，但身份变化更温和。它只是参数对照，不能据此认定哪个方案更安全。
- 图像整体清晰，仍有重建与发型、背景变化；单张偏中性样本不能证明多表情场景下的有效性。

## 实测记录
| 设置 | 重建图身份余弦相似度 | 匿名图身份余弦相似度 | FaRL属性损失 | 全流程耗时 |
|---|---:|---:|---:|---:|
| margin=0 | 0.7095 | 0.0009 | 226.28 | 37.7秒 |
| margin=0.5 | 0.7095 | 0.4983 | 225.75 | 37.7秒 |

以上身份值使用参与优化的 ArcFace，属于内部诊断指标，不是独立匿名化成功率。margin 本来就是优化目标，接近目标值不证明对其他识别器有效。当前数值遵循上游损失的输入处理；正式比较前应统一图片归一化及裁剪协议。
FaRL 属性损失不是表情准确率。未训练或接入表情分类器，未计算表情一致率。

## 环境与规模
RTX 5060 Laptop 8GB；Python 3.11；PyTorch 2.7.1+cu128；CUDA张量测试通过。
两次运行峰值 allocated GPU memory 均约 2.35GB，不包含桌面占用、驱动及其他程序。
输入 1 张 CelebA-HQ 示例；候选池 16；优化 50 步；seed=2026。
使用官方预训练 e4e、StyleGAN2、FaRL、ArcFace；仅优化潜变量。
与完整论文实验不同：小候选池、单样本、已对齐样本直接输入、混合精度优化。

## 在 PyCharm 看什么
1. 打开整个 `FALCO` 文件夹。
2. 图片：`outputs/FIRST_RESULT.png`。
3. 主流程：`scripts/run_smoke.py`，按反演、候选选择、潜变量优化、结果保存四段阅读。
4. 原始匿名化算法：`anonymize.py`；损失：`lib/id_loss.py` 与 `lib/attr_loss.py`。
解释器选择本项目 `.venv/Scripts/python.exe`，工作目录设为项目根目录。

## 再运行
```powershell
.venv\Scripts\python.exe scripts/run_smoke.py --margin 0 --pool 16 --steps 50
.venv\Scripts\python.exe scripts/run_smoke.py --margin 0.5 --pool 16 --steps 50
```
两个实验目录各有原图、重建图、候选、匿名图、潜变量、metrics.json、config.json 和逐步损失 history.json。
全组比较前还需统一测试集、独立身份识别器和表情分类器。

源码改动目前保存在本地，尚未推送 GitHub。
