# 数据集审计

- 根目录：`<local CelebA root>`（绝对路径已在提交前隐去）
- 时间（UTC）：2026-12-13T04:34:31+00:00

## 布局

| 检查 | 结果 |
|---|---|
| CelebA-HQ `data/` 图片数 | 0 |
| CelebA-HQ 三个 annotations 文件 | {'CelebA-HQ-to-CelebA-mapping.txt': False, 'CelebAMask-HQ-attribute-anno.txt': False, 'list_eval_partition.txt': False} |
| 原版 CelebA identity 条数 | 202599 |
| 原版 CelebA 唯一身份数 | 10177 |
| 原版 CelebA 划分条数 | 202599 |
| 划分计数 | {'0': 162770, '1': 19867, '2': 19962} |
| zip 条目数 | 202599 |
| zip 与标注文件名一致 | True |
| zip CRC 全量校验 | True |

## 归档

| 文件 | 大小/分卷 |
|---|---|
| `img_align_celeba.zip` | 1.44 GB |
| `img_align_celeba_png.7z` | 16 卷，共 11.59 GB，末卷 576.9 MB |
| `img_celeba.7z` | 14 卷，共 10.19 GB，末卷 649.0 MB |

## 结论

- 判定数据集：**CelebA (original, aligned 202,599)**
- This is the original CelebA, not CelebA-HQ. FALCO's loader expects data/<id>.jpg plus annotations/*.txt. The aligned images can support identity/attribute work and data checks, but they are not the course's CelebA-HQ anonymisation set.
