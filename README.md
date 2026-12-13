# 隐私保护人脸表情识别：小组协作仓库

本仓库用于六人共同管理 SimSwap、FALCO、NullFace、身份/表情评价、联合实验及报告。仓库名称暂为 FALCO，内容已扩展为小组项目。

**共享集成分支：`main`。每人从 main 建任务分支，通过 Pull Request 合并回 main。**

## 各同学的入口
| 成员 | 职责 | 提交位置 |
|---|---|---|
| A | 身份/表情评估 | `evaluation/`（用法见 `evaluation/README.md`），公共规则见 `protocol/` |
| B | SimSwap | `methods/simswap/` |
| C | FALCO | 现有根目录代码与 `scripts/`；入口见 `methods/falco/` |
| D | NullFace复现与运行 | `methods/nullface/` |
| E | NullFace掩码、参数及消融 | `methods/nullface/`，实验配置放 `configs/experiments/` |
| F | 系统演示、报告与PPT统筹 | `integration/`、`reports/` |

目录预留不代表相应同学已上传代码。当前已上传FALCO与此前独立评估实现，其余模块待各负责人提交。

## 项目结构
```text
methods/                 各匿名化方案的接入说明与独立实现
  simswap/               B同学
  falco/                 C同学（现有代码保持原位置）
  nullface/              D、E同学
 evaluation/             公共身份/表情评估入口
 protocol/               测试样本、指标和输出格式约定
 configs/experiments/    每次实验的固定参数
 integration/            系统演示和方法选择入口
 reports/                计划书、报告与PPT源文件
 scripts/                已有FALCO运行、训练和评价脚本
 lib/, models/           已有FALCO源代码
```

## 评估入口（A 已交付）

```powershell
python -m evaluation verify --datasets-root datasets --out outputs/evaluation/verification
python -m evaluation evaluate --manifest <方法清单>.json --classifier outputs/evaluation/verification/identity/classifier --out outputs/evaluation/<方法>
```

权重、预处理、类别顺序、TTA 和失败口径见 `evaluation/README.md` 与 `protocol/README.md`。

为了保留已经验证的运行方式，FALCO旧代码未搬家，也没有改成看似统一但尚未验证的包接口。其他模块分别维护依赖和虚拟环境。

## 新同学开始协作
1. 仓库所有者先在GitHub邀请你的账号为Collaborator；接受邀请后才有直接推送权限。
2. 克隆仓库，切换main，再建自己的任务分支。
3. 代码提交到自己的模块目录，公共规则调整需小组沟通。
4. 推送自己的分支，创建目标为本仓库main的Pull Request，由另一人检查后合并。

```powershell
git clone https://github.com/ZidengLin/FALCO.git
cd FALCO
git switch main
git pull --ff-only origin main
git switch -c codex/your-name-your-task
# 完成修改后
git add methods/your-method/
git commit -m "Describe this change"
git push -u origin codex/your-name-your-task
```

不能直接克隆另一个仓库到模块目录后提交它的隐藏`.git`目录。选择明确的上游版本，保留许可证与来源，或由小组统一配置submodule。

## 进一步说明
- [小组协作指南](doc/TEAM_GUIDE.md)
- [公共评价约定](protocol/README.md)
- [FALCO环境、代码入口与历史实验](PROJECT_README.md)
- [原作者FALCO说明](README_FALCO_UPSTREAM.md)

代码、配置、说明和小型统计可进入Git。数据、权重、完整生成结果、虚拟环境及日志另放共同网盘或本地，通过来源、版本、样本清单和文件哈希对应。大文件不随代码自动同步。
