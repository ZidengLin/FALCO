# 评估结果快照

这些文件由 `python -m evaluation ...` 生成，属于小型汇总，可随代码提交。
权重、数据、逐图大图与 `.pkl` 分类头不在此目录（见 `.gitignore`）。

| 目录 | 生成命令 | 内容 |
|---|---|---|
| `verification/` | `python -m evaluation verify --datasets-root datasets --out outputs/evaluation/verification` | 资产 SHA256、表情/身份核验指标、门槛判定 |
| `parity/` | `python -m evaluation parity --manifest datasets/pins_subset/manifest.json --limit 30 --out outputs/evaluation/parity` | 新管线与 `scripts/evaluation_models.py` 的逐图等价性 |
| `controls/` | `python -m evaluation.controls --n 30` 后接 `python -m evaluation evaluate ...` | copy / blur 敏感性对照（**不是**匿名化方法结果） |
| `dataset_audit/` | `python -m evaluation.dataset_audit --celeba-root <CelebA根目录> --crc` | 数据集布局、zip CRC、7z 分卷完整性 |
| `identity_classifier/classes.json` | 随 `verify` 生成 | 105 类 `class_order` / `label_to_index`、特征指纹、训练来源 |
| `deliverables/` | `python -m evaluation.export ...` | 任务表要求的四类提交物：数据划分、模型信息、逐图预测、三项指标汇总表 |

`classes.json` 是身份分类器的类别映射凭据；`classifier.pkl` 由 `verify` 在本地重新训练生成，
不提交（体积小但属于二进制产物，且应由持有数据的人重建）。

所有报告中的路径均为仓库相对路径；时间为 UTC。重新生成时以当前 `config.py` 中的权重
SHA256 与 `PREPROCESSING_ID` 为准，若替换权重必须先更新 `config.py` 并在报告中说明。
