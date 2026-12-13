# 公共评估：A 同学

> 任务原文：已有可运行脚本位于 `scripts/evaluate_batch.py`、`scripts/evaluation_models.py`、
> `scripts/run_pins_identity.py`、`scripts/evaluate_pins_anonymous.py`。可在本目录提交新评价模块及
> 方法无关入口。迁移旧脚本须验证，不只是改目录。统一权重、类别顺序、预处理、是否 TTA、测试样本划分
> 和失败口径，见 `protocol/README.md`。表情概率向量必须附类别顺序；身份分类器必须附对应类别映射，
> 不能仅共享特征提取器名称。

本目录是该任务的统一实现。旧脚本**保留在原位置**作为历史记录，新入口是 `python -m evaluation`；
迁移不是“换目录”，而是用 `evaluation.legacy_parity` 逐图证明新旧结果一致。

## 1. 结论速览

| 核验项 | 结果 | 证据 |
|---|---|---|
| 身份模型（SFace + 本地 LinearSVC，105 类） | 闭集准确率 **98.29%**（516/525），Macro-F1 98.28% | `reports/verification/verification.md` |
| 身份开集核验 | EER **4.27%**，AUC 0.9905，TAR@FAR=1e-3 86.19% | 同上 |
| 表情模型（ViT-B/16 FER-2013 INT8，7 类） | FER-2013 PrivateTest 准确率 **72.03%**（2585/3589），Macro-F1 71.47% | 同上 |
| 表情概率校准 | ECE 0.1801；水平翻转 TTA 在 655 张分层子集上准确率不变、ECE 0.1519 | 同上 |
| 旧脚本等价性 | 30/30 张逐图一致（检测、表情、128 维嵌入、概率差 ≤1e-6） | `reports/parity/parity.md` |
| 评估器敏感性对照 | 原图复制：身份保留 100%、表情一致 100%；重度模糊：68.97%、40% | `reports/controls/report.md` |
| 数据集审计 | 下载的是**原版 CelebA**（202,599 张，zip CRC 全通过），**不是 CelebA-HQ** | `reports/dataset_audit/dataset_audit.md` |

所有数字都绑定权重 SHA256、预处理版本、类别顺序与 TTA 模式，见 `verification.json` 的
`assets` / `models` 字段。

## 2. 目录结构

```text
evaluation/
├── __init__.py / __main__.py / cli.py   # python -m evaluation 入口
├── config.py            # 固定权重、SHA256、预处理版本、表情类别顺序
├── images.py            # 解码、YuNet 检测、224 裁剪、[-1,1] 归一化、TTA
├── models.py            # SFace 嵌入、ViT 表情分类（概率 + class_order）
├── classifiers.py       # LinearSVC 头 + classes.json（class_order / label_to_index）
├── metrics.py           # 准确率、Macro-F1、EER/AUC/TAR@FAR、ECE、Wilson CI、McNemar
├── protocol.py          # 清单 schema、状态枚举、路径解析
├── joint.py             # 方法无关的配对联合评估 + 报告生成
├── verify.py            # 模型核验套件（资产/表情/身份）
├── legacy_parity.py     # 与旧脚本逐图等价性核验
├── prepare_data.py      # FER-2013 / Pins 子集下载与清单生成
├── controls.py          # 评估器敏感性对照（不是匿名化方法）
├── dataset_audit.py     # CelebA / CelebA-HQ 布局与完整性审计
├── examples/manifest.example.json
├── reports/             # 已生成的核验、等价、对照、数据审计结果
└── tests/               # 25 个单元测试（指标、清单、聚合、持久化）
```

## 3. 安装

评估栈不依赖 PyTorch，可在普通 CPU 环境运行（FALCO 生成本身仍需 `.venv` 中的 torch）：

```powershell
python -m pip install -r evaluation/requirements.txt
```

实测环境：Python 3.13.2、numpy 2.2.4、OpenCV 5.1.0、onnxruntime 1.32.0、scikit-learn 1.6.1。

权重放在 `models/pretrained/evaluation/`（已被 `.gitignore` 排除），文件名固定为
`yunet.onnx`、`sface.onnx`、`emotion.onnx`、`emotion_config.json`、`emotion_preprocessor.json`。
来源与哈希见 `config.py` 的 `ASSETS`；`python -m evaluation assets` 可打印当前指纹。

```powershell
# 从 OpenCV Zoo / HuggingFace 重新下载（含镜像回退）
python -m evaluation prepare all --datasets-root datasets
```

## 4. 模型核验

```powershell
python -m evaluation verify --datasets-root datasets --out outputs/evaluation/verification
```

会依次产出 `verification.json`、`verification.md`、`identity/classifier/`（含 `classes.json`）。
核验门槛写在 `verify.py` 顶部，属于“能否信任这套评估”的最低线，不是论文基准：

- 身份闭集准确率 ≥ 90%，EER ≤ 15%；
- 表情准确率 ≥ 55%；
- 概率归一化、类别顺序、确定性、训练/测试哈希不重叠全部通过。

本次结果（FER-2013 PrivateTest 3,589 张；Pins 105 类 × 5 张测试）：

- 身份：516/525 正确；EER 4.27%；真配对余弦均值 0.528，假配对 0.079；
  训练/测试完全相同文件 0；重复推理嵌入完全一致。
- 表情：2,585/3,589 正确；各类召回率见 `verification.md`；概率和偏差 5.6e-16；
  重复推理概率差 0。
- 推理批次：该 INT8 模型含 50 个 `DynamicQuantizeLinear` 节点，激活量化尺度按当前批次
  统计量计算——同一张图换一个批次伙伴就会改变预测。实测 120 张样本中，batch=1 与
  batch=8 有 4 张标签不同。因此评测固定**逐张推理**，保证逐图表与汇总表严格一致
  （导出表的 2,585 与 `verification.json` 的 2,585 完全对得上）。

### 类别顺序：本次实际踩到的坑

FER-2013 的 CSV 用 **0=angry, 1=disgust, 2=fear, 3=happy, 4=sad, 5=surprise, 6=neutral**；
而表情模型的 `config.json` 的 `id2label` 是**字母序**（…, neutral, sad, surprise）。
如果直接把 CSV 的整数标签当作模型类别下标，sad/surprise/neutral 三类会整体错位：
同一批 3,589 张图，错误映射下准确率只有 43.5%，按名称映射后是 72.0%。

因此本实现的约定是：

- 清单里同时保存 `label`（原始整数）和 `label_name`（字符串）；
- 评分一律用 `label_name` 对照模型的 `class_order`，**不跨数据集复用整数下标**；
- 所有表情输出都带 `class_order`，所有身份输出都带 `class_order` + `label_to_index`。

## 5. 统一评估入口

任何方法（SimSwap / FALCO / NullFace / 以后新增）只要按下面的清单提交即可，评估器不知道方法内部：

```json
[
  {
    "sample_id": "pins_000",
    "method": "falco",
    "config_id": "m0-pool16-steps50",
    "status": "ok",
    "original_path": "datasets/pins_paired30/images/pins_000.jpg",
    "anonymous_path": "outputs/pins_falco30/0000_pins_000/anonymized.png",
    "error": null,
    "dataset": "pins",
    "split": "test",
    "label": "Adriana Lima"
  }
]
```

字段规则（`protocol/README.md` 第 7 条）：`sample_id`、`method`、`config_id`、`status`、
`original_path`、`anonymous_path`、`error` 必填；`error` 无错误时为 `null`。
`label` 只在有真实身份标签时填写；`dataset`/`split` 用于报告标注。

```powershell
python -m evaluation evaluate `
  --manifest outputs/pins_falco30/manifest.json `
  --classifier outputs/evaluation/verification/identity/classifier `
  --out outputs/evaluation/falco30 `
  --dataset pins --split test --tta none
```

输出：

| 文件 | 内容 |
|---|---|
| `summary.json` | 全量口径、按方法/按配置汇总、模型指纹、边界说明 |
| `per_image.json` / `per_image.csv` | 逐图两阶段预测、检测状态、余弦、失败原因 |
| `expression_predictions.json` | 每张图的表情概率向量 + `class_order` |
| `report.md` | 可直接放进报告的中文表格 |

### 失败与分母

- `generation_failed`、`missing_*`、`no_face_*`、`unreadable`、`evaluation_failed` 全部单列，
  不计入成功，也不当作“隐私保护成功”。
- 身份准确率的分母是“解码成功 + 双侧检出人脸 + 有标签 + 分类器可用”的配对数；
  其余配对进入 `unknown_identity_pairs`，并给出全计划口径的泄露率上下界。
- 表情一致率的分母是“双侧都得到预测”的配对数，另报“双侧均检出人脸”的严格子集。
- 未检出人脸的图像仍按旧脚本规则用整图做表情预测，但会带 `face_detected: false` 标记。

### 指标命名（不混用）

| 名称 | 定义 |
|---|---|
| `identity_accuracy` | 闭集分类准确率，只在有标签配对上报 |
| `identity_cosine` | SFace 嵌入余弦，**不是**概率/准确率 |
| `expression_consistency` | 原图与匿名图预测类别相同的比例 |
| `expression_accuracy` | 只在有表情标签的数据上报（FER-2013） |
| `eer` / `auc` / `tar_at_far` | 开集身份核验指标，来自真伪配对分数 |

## 6. 旧脚本迁移等价性

```powershell
python -m evaluation parity --manifest datasets/pins_subset/manifest.json --limit 30 `
  --out outputs/evaluation/parity
```

实现方式：`importlib` 载入 `scripts/evaluation_models.py`，对同一批图分别调用旧 `process()`
与新管线，逐图比较：

- 人脸检测结论一致；
- 表情类别一致；
- 128 维嵌入余弦 ≥ 1−1e-9；
- 7 类概率最大绝对差 ≤ 1e-6。

本次 30/30 全部通过（`reports/parity/parity.json`）。新代码没有复制旧脚本的隐式全局状态，
但保留了完全相同的检测缩放、最大人脸选择、`alignCrop` 对齐和 224 双线性预处理。

## 7. 测试

```powershell
python -m unittest discover -s evaluation/tests -t .
```

25 个用例覆盖：Wilson 区间、Macro-F1、EER/AUC 边界、ECE、McNemar、清单校验、
分母/失败聚合、类别映射持久化与不匹配报错、归一化与翻转一致性。

## 提交物清单（对应任务表 A 行右侧）

| 要求 | 位置 | 说明 |
|---|---|---|
| 数据划分 | `reports/deliverables/data_splits/` | FER 官方测试 3,589 张；Pins 子集 2,100 张（105 类 × 20，15 训练 / 5 测试），逐图 SHA256、种子与来源 |
| 模型信息 | `reports/deliverables/model_info.json` | 5 个权重 SHA256/来源、预处理、TTA、表情 `class_order`、身份 `class_order` + `label_to_index`、核验指标 |
| 逐图预测 | `reports/deliverables/per_image/` | 525 张身份测试逐图预测；3,589 张表情测试逐图预测 + 7 类概率 |
| 三项指标汇总表 | `reports/deliverables/three_metrics/` | 原图身份准确率 / 匿名图原身份识别率 / 表情一致率；含 SimSwap、FALCO、NullFace 待填模板 |

生成命令：`python -m evaluation.export --datasets-root datasets --verification ... --controls ... --out ...`。
三项指标表目前只有 copy/blur 敏感性对照（**不是**方法结果）；B/C/D/E 的清单接入后，
用 `python -m evaluation evaluate` 生成对应 `per_method` 行并填入模板。

## 8. 已知边界

- 身份准确率是**闭集**结果（105 个训练过的身份），不是开放集识别结论，也不能外推到
  “未见身份”的泛化能力；预训练 SFace 骨干可能见过这些公众人物。
- Pins 使用的是公开镜像的分层子集（105 类 × 20 张，15 训练 / 5 测试），不是完整 Pins；
  与原 Kaggle 包未逐字节核对。
- 表情模型是第三方预训练权重，FER-2013 训练划分未独立审计；72% 是部署核验，不是我们训练的成绩。
- 表情一致率只说明两次预测相同，两次可以同时错；它不等于表情准确率。
- 本目录的对照实验（copy / blur）只用于证明评估器方向正确，**不是**匿名化方法结果。
- 评测数据与权重不进 Git；`reports/` 只保存小型 JSON/Markdown/CSV 汇总。

## 9. 数据集提醒

课程/上游 FALCO 需要的是 **CelebA-HQ**（`data/0.jpg`… + `annotations/` 三个文件）。
本次审计的本地 CelebA 目录是**原版 CelebA**：202,599 张 178×218 对齐图，
`Anno/`、`Eval/` 完整，`img_align_celeba.zip` 条目数与 identity 标注完全一致且 CRC 全通过，
两个 7z 分卷序列也完整；但目录结构与 CelebA-HQ 不同，FALCO 加载器不能直接使用。
若要做匿名化实验，需要另取 CelebA-HQ（或把原版图与 HQ 映射表对齐后自行构建），
并保留映射来源。详见 `reports/dataset_audit/dataset_audit.md`。
