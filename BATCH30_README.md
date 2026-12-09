> 最新：Pins数据源和身份分类评价已完成，请看 IDENTITY_RESULT_README.md；下面保留此前阶段记录。

# 首批30张 FALCO 实验：先看这个

## 查看入口
- `outputs/joint_evaluation/REPORT.html`：用浏览器打开，包含全部30组图片和评分，可点开大图。
- `outputs/joint_evaluation/CONTACT_SHEET.png`：全部原图与匿名图总览。
- `outputs/joint_evaluation/核心统计.csv`：Excel可打开的简表。
- `outputs/joint_evaluation/per_image.csv`：逐图评分、表情预测、检测状态和独立身份相似度。

## 已完成
1. 获取 CelebA-HQ 镜像 validation 的连续30条图像，固定清单。
2. 全部30张完成FALCO匿名化：16候选、50步、margin=0、seed=2026。
3. 独立SFace身份特征评价（与优化时的ArcFace不同），YuNet检测并对齐。
4. 部署FER-2013表情模型，在每类30张、共210张测试样本上验证。
5. 原图与匿名图的表情一致率和逐图结果汇总。
没有开始方法优化。

## 结果
- 30/30成功生成及评价，人脸检测配对完整30/30。
- 表情预测一致24/30，即80%。不一致6张：00000、00005、00016、00019、00022、00025。
- 原图预测类别：happy 17张、neutral 12张、fear 1张，并未覆盖七类真实表情。
- 独立SFace平均余弦：重建约0.658，匿名约0.198。未经阈值校准，不是成功率。
- FER分层测试样本准确率：146/210，约69.52%，不是完整测试集成绩。
- 模型计算阶段合计约621秒；不含全部进程启动和数据下载时间。

## 尚未完成：Pins身份分类
公开Kaggle下载端点反复返回HTTP404；找到的HF同名镜像只有README，没有图片。
因此未在Pins上训练身份分类头，也没有身份分类准确率，未用自配标签伪造。
已准备 scripts/train_identity.py：独立SFace嵌入+LinearSVC，有真实标签后按固定种子分层训练/测试并保存模型。
当前SFace是身份特征模型，不是已训练好的Pins分类器。

## 结论边界与下一次共同讨论
本批用于诊断，不是完整论文复现，也不是总体性能排名。连续取样存在偏差。
当前FER模型是第三方预训练模型部署，不是我们从零训练；其原训练划分未独立审计。
CelebA-HQ这30张无真实表情/身份标签，所以只报告表情预测一致率和身份相似度，不报告虚假的准确率。
FALCO小候选池、直接输入已有对齐图像及混合精度，与完整论文协议不同。
下一次先共同检查6张表情变化样本，并区分重建阶段与匿名优化阶段的影响，再决定是否/如何改方法。
所有模型/样本来源、参数和SHA256见 MODEL_AND_DATA_SOURCES.json。

## 运行代码
- scripts/run_batch.py：批量FALCO。
- scripts/evaluate_batch.py：独立身份与表情评价。
- scripts/evaluation_models.py：评估网络与预处理。
- scripts/build_batch_report.py：重建可视报告。
解释器使用本项目 .venv/Scripts/python.exe，工作目录为FALCO根目录。
源码与结果已保存在本地，尚未推送GitHub。
