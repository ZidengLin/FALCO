> 本文件为起步阶段记录，当前已完成单图运行。最新状态请看 FIRST_RESULT_README.md 和 outputs/RUN_STATUS.json。

# FALCO 复现起步记录

日期：2026-11-24

## 已完成
- 下载官方源码，版本 1cbf5f90ffc8de1ac1bafb287a2c1a9882bf798a。
- origin：https://github.com/ZidengLin/FALCO
- upstream：https://github.com/chi0tzp/FALCO
- 当前分支：codex/falco-reproduction。
- 尚未安装依赖、下载权重与数据、运行模型、提交或推送。

## Windows 兼容处理
官方 lib/aux.py 使用 Windows 保留名称，导致正常检出失败。
改名为 lib/falco_aux.py，并修改 lib/__init__.py 的唯一导入；算法未修改。
逐文件核对 311 个文件（忽略换行差异），兼容文件通过语法解析。

## 方法与代码
1. extract_features.py：提取原图身份与属性特征。
2. create_fake_dataset.py：生成合成人脸候选池、潜变量及特征。
3. pair_nn.py：匹配属性相近的候选人脸。
4. invert.py：把原图反演到 GAN 潜空间，保存重建图与潜变量。
5. anonymize.py：逐图优化潜变量，平衡身份混淆和属性保留。
6. visualize_dataset.py：查看各阶段结果。
主要输出是匿名图片、优化后的潜变量和实验配置，不是从零训练生成器。

## 数据准备
参见 doc/datasets.md。CelebA-HQ 根目录需要 data/ 图片，以及 annotations/ 下的：
- CelebA-HQ-to-CelebA-mapping.txt
- CelebAMask-HQ-attribute-anno.txt
- list_eval_partition.txt
小样本也需适配加载器的标注与划分，不能仅放图片。
lib/celebahq.py 对反演结果路径有固定约定，执行前需核对。

## 下一步
1. 盘点 Python/Conda，建立独立环境。当前命令行 Python 为 3.14.6，不直接在现有环境安装上游未锁定依赖。
2. 核对 RTX 5060 Laptop 对应的 PyTorch/CUDA 兼容性及自定义扩展编译条件。
3. 准备数据和预训练权重，固定 5–10 张输入，先缩小候选池验证流程，记录与正式设置差异。
4. 分阶段实测显存和耗时，不直接跑官方大批量示例。
5. 保存原图—反演重建图—匿名图对应关系，再接入身份与表情评估。
