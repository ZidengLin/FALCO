# 小组Git协作：最小流程

## 两个工具的区别
Git负责本地版本存档；GitHub负责网上备份、协作和审查。
保存文件不会自动上传。Commit是本地保存版本，Push才是上传到GitHub。

## 当前仓库
- origin：你自己的GitHub副本 https://github.com/ZidengLin/FALCO
- upstream：原作者 https://github.com/chi0tzp/FALCO
- main：全组共享集成分支。
- codex/falco-reproduction：此前FALCO复现历史分支，不作为新的公共集成目标。
不要把课程修改推到upstream。原作者分支cvpr23目前保留不动。

## 推荐协作方式
1. 在GitHub仓库 Settings → Collaborators 中，由仓库所有者邀请同学的GitHub账号。
2. 同学克隆仓库并切换到main共享分支。每人再建立自己的任务分支。
3. 完成一个明确任务后commit，push自己的分支，在GitHub创建Pull Request。
4. 另一人检查修改和运行记录，再合并。不要几个人直接覆盖同一分支。

新增协作者是仓库权限变更，本次未自动邀请任何人。公开仓库可被他人查看；不能把账号密码、密钥、私人文件放进代码。

## 命令例子
```powershell
git clone https://github.com/ZidengLin/FALCO.git
cd FALCO
git switch main
git pull --ff-only origin main
git switch -c codex/your-name-your-task
# 修改并检查代码
git status
git diff
git add scripts/your_file.py
git commit -m "Describe the completed change"
git push -u origin codex/your-name-your-task
```
随后用GitHub的Compare & pull request提交合并申请。合并前确认目标分支是main共享分支，避免默认选择原作者仓库。

## 应当放进Git的内容
代码、依赖清单、固定实验参数、小型说明和可公开的结果汇总。
数据、模型大文件、完整图片结果用共同网盘保存；共享清单和下载来源，保持样本编号一致。
`.gitignore`已排除`.venv/`、`models/pretrained/`、`datasets/`、`outputs/`和`logs/`。

## FALCO和NullFace如何配合
本仓库先管理FALCO和公共评价代码。D、E可在自己的分支接入NullFace入口；建议独立虚拟环境，不直接覆盖FALCO依赖。
先统一输入样本、输出编号和评价模型，再比较分数。不同测试集或分类器的分数不能直接排名。

日常由Codex协助执行这些命令也可以；你负责确认任务和检查结果，无需先熟练使用终端。
