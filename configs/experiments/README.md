# 固定实验配置

B/C/D/E在这里提交各自参数的JSON或YAML；一个文件对应一个明确实验，不保存账号、密钥或本机绝对路径。
推荐字段：experiment_id、method、upstream_commit、weights_sha256、dataset_manifest、split、seed、parameters、evaluation_config。
配置示例须标明是否实际运行，不能把计划当结果。
