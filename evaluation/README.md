# 公共评价：A同学

已有可运行脚本位于 scripts/evaluate_batch.py、scripts/evaluation_models.py、scripts/run_pins_identity.py、scripts/evaluate_pins_anonymous.py。
可在本目录提交新评价模块及方法无关入口。迁移旧脚本须验证，不只是改目录。
统一权重、类别顺序、预处理、是否TTA、测试样本划分和失败口径，见 protocol/README.md。
表情概率向量必须附类别顺序；身份分类器必须附对应类别映射，不能仅共享特征提取器名称。
