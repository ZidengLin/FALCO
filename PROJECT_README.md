# 模式识别大作业：FALCO复现与评价

这是 CVPR 2023 FALCO 官方代码的课程复现分支。原作者说明见 [README.md](README.md)，原许可证保留在 [LICENSE](LICENSE)。

## 先读这里
- [团队协作说明](doc/TEAM_GUIDE.md)：分支、提交、推送和多人协作。
- [FALCO首批30张说明](BATCH30_README.md)：CelebA-HQ单批实验。
- [身份分类结果说明](IDENTITY_RESULT_README.md)：Pins镜像子集身份分类和配对评价。
- [单图起步说明](FIRST_RESULT_README.md)：首次跑通结果。

## 当前实验快照
| 实验 | 结果 | 范围 |
|---|---|---|
| CelebA-HQ匿名图生成 | 30/30 | 小候选池，固定参数，诊断样本 |
| 表情预测一致率 | 24/30 = 80% | 没有真实表情标签，不是表情准确率 |
| FER表情模型验证 | 146/210 = 69.52% | 每类30张，不是全量测试集 |
| Pins镜像原图身份分类 | 516/525 = 98.29% | 105类分层子集，独立测试 |
| Pins配对原图身份分类 | 30/30 | 预先选定的30人各一张 |
| Pins匿名图原身份识别 | 0/30 | 不等于绝对隐私保证或完整数据集结论 |

这些是此前已保存的实验记录，不是本次重新训练的成绩。独立SFace骨干+本地训练SVM与FALCO内部ArcFace分开使用。镜像来源与小样本限制见各实验说明。

## 代码入口
- `scripts/run_smoke.py`：单图FALCO核心流程。
- `scripts/run_batch.py`：批量生成。
- `scripts/preflight.py`：检查环境和模型文件。
- `scripts/evaluate_batch.py`：独立身份特征与表情评价。
- `scripts/run_pins_identity.py`：Pins镜像子集身份分类训练和测试。
- `scripts/evaluate_pins_anonymous.py`：同一分类器评价匿名化前后。
- `scripts/prepare_evaluation_assets.py`：获取评估资源。
- `scripts/download_weights.py`：续传官方FALCO权重并校验。

## 本地环境
建议使用独立 Python 3.11 环境。`requirements-local.txt` 固定了核心版本；NVIDIA环境使用匹配的CUDA版PyTorch。当前实测环境为 PyTorch 2.7.1+cu128 / torchvision 0.22.1+cu128。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.venv\Scripts\python.exe scripts/preflight.py
```

仓库只保存代码、配置与说明。环境、模型权重、数据集、运行日志及完整结果不在Git中；需按脚本和来源说明另行准备。首次克隆后preflight缺资源是正常状态，不代表已经可直接推理。具体数据目录由官方 `doc/datasets.md` 说明；脚本运行工作目录为仓库根目录。

## 资源来源
- FALCO：https://github.com/chi0tzp/FALCO
- Pins格式公开镜像：https://huggingface.co/datasets/AI-Solutions-KK/face_recognition_dataset
- CelebA-HQ镜像：https://huggingface.co/datasets/mattymchen/celeba-hq
- FER镜像：https://huggingface.co/datasets/Jeneral/fer-2013
- 表情模型：https://huggingface.co/onnx-community/vit-face-expression-ONNX
- SFace/YuNet：https://github.com/opencv/opencv_zoo

报告中须注明第三方资源及AI辅助；保留原作者许可证，不将已有算法声称为自行原创。
