# 身份识别：数据源已解决，真实评分已完成

## 直接查看
- outputs/pins_identity/REPORT.html：图片、预测身份和成绩。
- outputs/pins_identity/核心统计.csv：Excel可打开。
- outputs/pins_identity/baseline_predictions.csv：525张原图逐张预测。
- outputs/pins_identity/anonymous_predictions.csv：30张配对逐张预测。

## 结果
- 本地分类器：预训练 SFace 特征 + 本地训练 LinearSVC，105个身份类别。
- 下载2100张：每类15张训练、5张测试。实际1574张训练，1张训练图片未检测到人脸，525张测试均可评价。
- 原图测试：516/525正确，准确率98.2857%，Macro-F1约98.2828%。
- 预选配对测试：30人各1张，原图30/30正确，FALCO后仍被判为原身份0/30，即0%。
- 完全相同文件跨训练/测试重叠0；近似重复尚未审计。

0/30不是绝对隐私保证，不表示人类或其他模型永远认不出，也不证明表情保留。此批Pins图像并非此前的CelebA-HQ30张，请勿混用分母。

## 数据来源与核对
公开镜像 https://huggingface.co/datasets/AI-Solutions-KK/face_recognition_dataset
版本 98adc28fb357261641db208b377e0946ba7369c8。
目录共105类、17534张，保留Pins人名目录和原始文件名；本次分层抽取2100张。
2100张均与镜像Git/LFS文件哈希一致。没有与失效的Kaggle原包逐文件核对，因此称Pins格式公开镜像子集。
具体划分见 datasets/pins_subset/manifest.json，来源见 provenance.json。
训练/测试按seed2026固定，配对30人按seed2027预选，没有按预测正确与否挑选。

## 代码和重跑
- scripts/download_pins_subset.py：下载有标签子集。
- scripts/run_pins_identity.py：独立特征提取、分类头训练和测试。
- scripts/run_batch.py --input-dir datasets/pins_paired30/images --output-root outputs/pins_falco30：FALCO配对实验。
- scripts/evaluate_pins_anonymous.py：使用同一分类器评价原图和匿名图。
- scripts/build_pins_report.py：生成图片报告。
解释器为本目录 .venv/Scripts/python.exe，工作目录为FALCO根目录。

本次未优化FALCO，未把余弦相似度当准确率，未重训SFace骨干。结果是小规模闭集实验，不是全量Pins或未见身份泛化成绩；预训练骨干可能见过这些公众人物。不能与队友不同划分/模型的分数直接排名。
