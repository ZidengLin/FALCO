# 提交物：数据划分 / 模型信息 / 逐图预测 / 三项指标

本目录对应任务表中 A 行右侧的三项提交要求，全部由
`python -m evaluation.export` 从核验结果和清单生成，避免手工抄表。

| 要求 | 文件 | 内容 |
|---|---|---|
| 数据划分 | `data_splits/fer2013_test_split.csv` | FER-2013 官方测试划分（PrivateTest）3,589 张，逐图 `label_name` 与 SHA256 |
| 数据划分 | `data_splits/pins_subset_split.csv` | Pins 镜像子集 2,100 张：105 类 × 20，15 训练 / 5 测试，逐图 SHA256 与来源路径 |
| 数据划分 | `data_splits/split_summary.json` | 类别计数、抽样种子、划分规则、来源与边界 |
| 模型信息 | `model_info.json` | 5 个权重文件的 SHA256/来源、预处理、TTA、表情类别顺序、身份 `class_order` 与 `label_to_index`、核验指标 |
| 逐图预测 | `per_image/identity_test_predictions.csv` | 525 张测试图的真实身份、预测身份、是否正确、决策 margin |
| 逐图预测 | `per_image/expression_test_predictions.csv` | 3,589 张测试图的表情真值、预测、是否正确、7 类概率向量 |
| 三项指标 | `three_metrics/three_metrics_controls.csv` / `.md` | 原图身份准确率、匿名图原身份识别率、表情一致率（含分母） |
| 三项指标 | `three_metrics/three_metrics_template.csv` | SimSwap / FALCO / NullFace 待填模板，接到方法结果后由评估入口生成 |

## 关键口径

- **身份**：闭集 105 类。原图准确率与匿名图原身份识别率使用同一批配对、同一分母；
  未检出/生成失败/无标签的配对不进入分母，另列为 unknown。
- **表情**：一致率 = 原图与匿名图预测类别相同的对数 / 双侧都有预测的配对数。
  表情准确率只在 FER-2013 有标签数据上计算，二者不可混用。
- **逐图预测与汇总一致**：表情模型含 `DynamicQuantizeLinear`，批量推理会改变单图结果，
  因此所有评测固定逐张推理；`expression_test_predictions.csv` 的正确数 2,585 与
  `verification.json` 的 2,585/3,589 完全一致。
- **类别顺序**：FER-2013 的 CSV 整数顺序是 `angry…sad,surprise,neutral`，模型
  `id2label` 是字母序；所有评分按 `label_name` 映射，绝不直接复用整数下标。

## 重新生成

```powershell
python -m evaluation verify --datasets-root datasets --out outputs/evaluation/verification
python -m evaluation evaluate --manifest outputs/evaluation/controls/manifest.json `
  --classifier outputs/evaluation/verification/identity/classifier `
  --out outputs/evaluation/controls/report --dataset pins --split test
python -m evaluation.export --datasets-root datasets `
  --verification outputs/evaluation/verification `
  --controls outputs/evaluation/controls/report/summary.json `
  --out outputs/evaluation/deliverables
```

方法接入后，用该方法的清单跑一次 `evaluation evaluate`，把 `per_method` 的三项指标填入
`three_metrics_template.csv`（或直接引用该方法的 `summary.json`）。
