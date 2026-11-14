# 离线训练

训练、SPSA、候选筛选、对战评估、灵敏度分析及训练配置均放在此目录。训练单向调用 `gemulator/` 中的规则和 AI；游戏无需安装、导入或复制本目录。

训练与全项目测试使用 Python 3.10 或更新版本，运行依赖为空。请在仓库根目录使用已有的 uv 环境：

```powershell
uv run python -m training.scripts.train_ai train --run .artifacts/evolution-new --config training/config/ai_training_elite.json --initial config/ai_params_best.json
uv run python -m training.scripts.train_ai train --run .artifacts/evolution-new --resume
uv run python -m training.scripts.sensitivity_ai run --run .artifacts/best-sensitivity --pairs 32
```

`training/config/` 内包含训练模板及 43 维搜索空间；根目录 `config/` 保存游戏参数。规则、参数类和搜索实现仍由根目录 `gemulator/` 维护，训练不会另存一套会漂移的规则。

每个新批次将 `gemulator/` 与 `training/` 中实际依赖的代码一同冻结到自己的 `frozen/` 目录。旧批次恢复时继续运行原冻结程序，不修改已有实验、种子、结果或冻结代码；旧快照中的目录布局由快照自己维护。命令 `python -m scripts.train_ai` 保留兼容，Python 导入使用 `training.training`、`training.training_matches` 等模块。

训练结果须显式导出和复制后才会影响游戏。静态发布及桌面启动默认读取根目录 `config/ai_params_best.json`，训练模板及搜索空间保存在 `training/config/`。

详细协议、筛选与晋级条件见 [训练说明](docs/ai-training.md)，灵敏度实验见 [灵敏度说明](docs/ai-sensitivity.md)。
