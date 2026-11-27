# 换数据集时如何组织训练

同一种方法始终在对应的长期分支训练。换任务、换数据集、改训练步数或换算力时，在该分支的 `configs/` 下添加或调整配置。不要为数据集、机房、账号或一次训练新建分支。

## 选择方法分支

| 方法 | 长期分支 | 当前配置或入口 |
|---|---|---|
| JEPA 动作条件力特征对齐（默认分支） | `codex/jepa-action-force-latent-align` | `configs/experiments/jepa_selected.json` 选视觉骨干，`scripts/cosmos/launch_jepa_selected.sh` 启动 |
| Reference 轨迹与进度读取 | `codex/reference-audit-dataset` | `scripts/cosmos/launch_reference_audit.sh`，输入含已准备的缓存和 reference bank |
| FastWAM 基线 | `codex/ablation-rm71d78-fastwam` | `configs/ablation/fastwam.yaml` |
| ForceVLA 基线 | `codex/ablation-rm71d78-forcevla` | `configs/ablation/forcevla.example.json` |
| π0.5 基线 | `codex/ablation-rm71d78-pi05` | `configs/ablation/pi05.example.json` |

分支名中的 `rm71d78` 是历史命名。同一基线训练榫卯、擦拭或新数据集时，继续使用该基线分支。

## 在同一分支添加一套配置

1. 从该方法已经可运行的配置复制一份，以数据集和实验命名。例如 FastWAM 的榫卯配置可放在 `configs/ablation/fastwam_sunmao80.yaml`。保留原配置，便于复现实验。
2. 按现有配置格式填写新数据集的来源、训练与验证划分、观测和动作表示。缓存、归一化统计和 reference bank 应与本次数据及其预处理相匹配。指定训练步数、batch size 和本次运行的输出目录。
3. 从该方法的原有入口传入新配置。三个基线的启动脚本接受配置文件路径。当前 JEPA 和 Reference 的部分参数仍通过命令行传递，且旧入口含 RM71D78 专用假设。首次接入不同格式或规模的数据时，在同一方法分支把这些参数接到配置读取逻辑，并核对数据校验和实际使用的划分。后续同格式数据沿用这个入口，只增加配置。
4. 提交前检查解析后的数据路径、示教数量、动作维度和缓存身份。训练记录保留方法分支、提交号、配置路径及数据版本；用这些信息定位一次训练。

例如，在榫卯与擦拭数据上对照 π0.5 时，两份配置均放在 `codex/ablation-rm71d78-pi05` 的 `configs/ablation/` 下。两次运行分别指定配置文件与输出目录。
