# 宝石模拟器（Gemulator）

双人基础版宝石桌游，支持人人、人机和 AI 自战，以及记录导入、导出和复盘。源码运行需要 Python 3.10+ 和 uv。

## 使用方法

```powershell
uv run --no-dev python main.py
```

程序会自动打开浏览器。服务默认监听 `127.0.0.1:8000`，端口被占用时会选择空闲端口。局域网访问可指定 `--host 0.0.0.0`。加上 `--no-browser` 可单独启动服务。

默认人类先手、AI 后手。新建对局时可切换对战模式。点击“AI 走一步”或“开始自动对局”控制 AI。每个 AI 席位的思考强度都能随时修改，正在进行的计算会按新强度重启。

点击“复盘”可逐步查看牌桌记事。开启评分后，可查看实际操作、购牌、预留、盲抽和换币组合的估值。胜率基于双方公开信息和模型价值头，结束后显示实际结果。导入记录时若有进行中的对局，须确认覆盖。导入后会自动进入复盘。

记录以增量 JSON 保存开局、每步行动和实战评分摘要，可在 EXE 和静态版之间互导。导入和 KIFU 转换使用 `schema: 3` 录像。文件包含真实牌堆顺序与盲抽卡牌。原生版进度保存在服务内存，静态版进度保存在当前浏览器标签页。

导出的 JSON 可以转换为 BGA 棋谱所用的 Splendor KIFU v1.2 格式。

```powershell
uv run python -m scripts.convert_kifu "gemulator-record.json" -o "match.kifu"
```

省略 `-o` 时在原文件旁生成同名 `.kifu`。游戏和 KIFU 使用相同的 BGA 编号，例如 `c00` 对应 `C0`，`n04` 对应 `N4`。发展卡为 `c00` 至 `c89`，贵族为 `n00` 至 `n04` 和 `n06` 至 `n10`，`n05` 和 `n11` 留空。转换保留实际补牌、盲抽、支付及 `WUGRKD` 宝石顺序。若录像停在拿取宝石后等待归还，请完成归还后再导出。

## 打包

### Windows EXE

```powershell
uv run --extra speedup python -m PyInstaller --noconfirm gemulator.spec
```

双击 `dist/Gemulator.exe` 启动。EXE 内含 NumPy 和 `gemulator.spec` 中 `AI_MODEL` 指定的权重。可用 `--ai-model` 指定其他 Gemulator 检查点。`--ai-backend auto` 默认在可用时选用 NumPy，也可显式选择 `numpy` 或 `python`。

从源码启用 NumPy 的命令如下。

```powershell
uv run --no-dev --extra speedup python main.py --ai-backend numpy
```

### 静态网页

```powershell
uv run --no-dev python scripts/vendor_runtime.py
uv run --no-dev python build_static.py
uv run --no-dev python serve_static.py
```

发布 `dist/static/` 的内容即可，或使用 `dist/static.zip`。静态版在浏览器工作线程里用 MicroPython 执行规则和搜索，用 JavaScript 执行模型推理。可用 `build_static.py --ai-model 路径` 更换打包权重。

## AI 与权重

两种版本默认加载 `config/expert-30u.json.gz`。先手和后手共享权重，模型以当前行动方编码局面。MCTS 综合策略先验、访问次数与局面估值，搜索完整合法行动，包括支付组合、选贵族、换币和预留时归还宝石。

AI 先做一步必胜检查。先手触发终局后，求解器仍会检查后手最后一回合能否追平或反超。同分时按已购发展卡数量判定。声望达到 7 或进入最后一轮时，标准、深度和极限思考分别可检查该方接下来的 2、3、4 个完整回合。归还宝石和选择贵族计入同一个回合。

必胜求解器验证对手的合法应对和所有可能的补牌。对手的盲预留保留在同级未见牌池中。找到唯一必胜首着时直接执行，有多手时按 MCTS 评分选择。AI 优先避开已证实会输的走法。标准、深度和极限的多手验证对每方分别限 3,000、7,000、13,000 个搜索节点，计时预算分别为 120、220、350 毫秒。

复盘分别报告双方的必胜检查结果，可展开一条示例路线或反例。超时、节点用尽或分析所需的私有信息不可见时显示「未判定」。已证实的走法显示 `+100.0` 或 `-100.0`，对应评分包含 `forced_win` 或 `forced_loss` 及 `mate_depth`。当前胜率依旧来自模型的公开信息估计，必胜证明单独展示。

| 思考强度 | 参数值 | 每次搜索的模拟预算 |
| --- | --- | ---: |
| 标准思考 | `standard` | 400 |
| 深度思考 | `strong` | 800 |
| 极限思考 | `extreme` | 1600 |

需要 MCTS 时，落子与复盘共用这三档预算。复盘显示各候选的评分和搜索访问次数。尚未判定胜负且访问 0 次的行动使用执行后的局面估值。盲抽估值来自当时可见信息下的牌堆采样。双方胜率按先手、后手、平局排列，局面估值换算时采用约 2% 的平局先验，并随双方估值差增大而降低。

### 自对弈训练

```powershell
uv run --extra speedup python -m scripts.train_mcts train --run .artifacts/mcts-training --iterations 10 --backend numpy --jobs 16
uv run --extra speedup python -m scripts.train_mcts train --run .artifacts/mcts-training --resume --iterations 20 --backend numpy --jobs 16
```

新训练默认从内置模型开始。`--initial` 可指定一个兼容的 `.json` 或 `.json.gz` 模型。可通过 `train --help` 查看模拟次数、每轮自对弈局数、批量推理与训练参数。`--iterations` 指本次训练的目标总轮数。训练生成的 `checkpoint.json.gz` 可用于两种打包。

## 文件简介

| 路径 | 用途 |
| --- | --- |
| `main.py`、`gemulator.spec` | 服务入口与 EXE 打包 |
| `gemulator/engine.py`、`gemulator/catalog.py` | 双人规则与基础版卡牌 |
| `gemulator/rules.py` | 完整回合的枚举与执行、局面视角 |
| `gemulator/api.py`、`gemulator/storage.py` | 接口、内存对局与复盘 |
| `gemulator/ai/bruteforce/` | 一步终局检查、多回合必胜证明与盘面分析 |
| `gemulator/ai/mcts/`、`config/expert-30u.json.gz` | MCTS、策略与价值网络、默认权重 |
| `gemulator/ai/backend/` | NumPy 推理与训练运算；EXE 只包含推理部分 |
| `static/`、`build_static.py`、`serve_static.py` | 共享 UI、静态打包与预览 |
| `gemulator/ai/training/`、`scripts/train_mcts.py` | 离线自对弈、训练与权重对战，不随两个版本打包 |

## API 参数

原生版使用 HTTP。静态版使用相同路径与数据格式，通过 `Gemulator.request(path, options)` 在浏览器中调用。

| 方法与路径 | 参数 |
| --- | --- |
| `GET /api/state` | 可选 `viewer`（`0` 或 `1`） |
| `GET /api/replay` | `step` 从 `0` 开始，可选 `viewer`、`game_id`、`session_id` |
| `GET /api/replay-analysis` | 同复盘接口，另可传 `level`、`request_id`，`mode` 默认为 `actions`。返回推荐行动、复盘估值、`win_rate.probabilities` 和双方的 `mate` 分析 |
| `POST /api/actions` | `revision`、`player_id`、`action`，以及行动所需的 `tokens`、`card_id`、`level`、`payment`、`noble_id` 或 `return_tokens` |
| `POST /api/new-game` | `revision`，可选 `names`、`controllers`、`seed`、`ai_levels`。`null` 或省略种子时使用系统随机源 |
| `POST /api/ai-step` | `revision`，可选 `automatic`。设为 `true` 时仅在自动对局启用后落子 |
| `POST /api/ai-control` | `revision`，以及 `running` 或按席位排列的 `ai_levels` |
| `POST /api/replay-analysis-cancel` | `step`、`viewer`、`level`、`game_id`、`session_id`，可选 `request_id` |
| `GET /api/record/export` | 返回可导入的增量 JSON |
| `POST /api/record/import` | `revision`、`record` |

修改局面的请求可带 `session_id`，用于拒绝服务重启前的操作。`revision` 使用当前 `/api/state` 返回的版本。
