# 联合评估报告

- 数据集：`pins` / 划分：`test`
- 记录数（计划）：90
- 预处理：`yunet-largest-face-640-crop-224-rgb-bilinear-mean0.5std0.5-v1`；TTA：`none`
- 生成时间（UTC）：2026-12-13T08:44:29+00:00

## 样本与失败口径

| 项目 | 数量 |
|---|---|
| 计划样本 | 90 |
| 成功解码并完成预测 | 90 |
| 可用于身份准确率（有标签、双脸、分类器） | 89 |
| 可用于表情一致率（双侧预测存在） | 90 |

状态分布：

| 状态 | 数量 |
|---|---|
| `ok` | 90 |

## 隐私：身份识别

| 指标 | 数值 | 分子/分母 |
|---|---|---|
| 原图身份准确率 | 100.00% | 89/89 |
| 匿名图原身份识别率 | 89.89% | 80/89 |
| 身份余弦（均值） | 0.8148493124267903 | n=89 |

全计划口径的匿名图泄露率区间：下界 88.89%，上界 90.00%（未知配对 1）。

## 效用：表情预测

| 指标 | 数值 | 分子/分母 |
|---|---|---|
| 表情一致率 | 73.33% | 66/90 |
| 双侧均检出人脸时的一致率 | 73.33% | 66/90 |

表情类别顺序：`angry, disgust, fear, happy, neutral, sad, surprise`

## 按方法

| 方法 | 计划 | 可评 | 原图身份准确率 | 匿名身份保留率 | 表情一致率 | 身份余弦均值 |
|---|---|---|---|---|---|---|
| control-blur-heavy | 30 | 30 | 100.00% | 68.97% | 40.00% | 0.5526556088721943 |
| control-blur-light | 30 | 30 | 100.00% | 100.00% | 80.00% | 0.8831525382896906 |
| control-copy | 30 | 30 | 100.00% | 100.00% | 100.00% | 1.0 |

## 边界

- Identity accuracy is closed-set over the trained identity list; it is not an open-set identification claim.
- Cosine similarity is a feature similarity, not a probability or an accuracy.
- Expression consistency only says two predictions agree; both can be wrong.
- Pairs without both faces or without a label are excluded from the paired metric and reported as unknown.
- Datasets and models are fixed per report; scores from different splits or heads are not directly rankable.

> 本报告不把未检出、生成失败或缺少预测计为成功隐藏身份；也不把余弦相似度当作准确率。
