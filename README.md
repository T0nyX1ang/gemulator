# 宝石模拟器（Gemulator）

双人基础版宝石桌游，支持人人、人机和 AI 自战，以及记录导入、导出和复盘。源码运行需要 Python 3.10+ 和 uv。

## 使用方法

```powershell
uv run --no-dev python main.py
```

程序会自动打开浏览器。服务默认监听 `127.0.0.1:8000`，端口被占用时会选择空闲端口。局域网访问可指定 `--host 0.0.0.0`。加上 `--no-browser` 可单独启动服务。

默认人类先手、AI 后手。新建对局时可切换对战模式。点击“AI 走一步”或“开始自动对局”控制 AI。每个 AI 席位的思考强度都能随时修改，正在进行的计算会按新强度重启。

预留后若持有超过 10 枚宝石，可以先查看自己的盲抽牌或市场补牌，再选择归还哪枚宝石。牌桌记事和复盘把预留、归还及选择贵族计为同一回合。AI 也在看到实际抽牌结果后选择归还。

点击“复盘”可逐步查看牌桌记事。开启评分后，可查看实际操作、购牌、预留、盲抽和换币组合的估值。当前视角已证明一方必胜时，该方胜率显示为 100%，其余局面使用公开信息和模型价值头估计，终局显示实际结果。导入记录时若有进行中的对局，须确认覆盖。导入后会自动进入复盘。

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

两种版本默认加载 `config/expert-30u.json.gz`。先手和后手共享权重，模型以当前行动方编码局面。MCTS 综合策略先验、访问次数与局面估值，搜索支付组合、选贵族、换币和预留翻牌后的归还选择。

AI 从当前行动方视角先做一步必胜检查。先手触发终局后，求解器仍会检查后手最后一回合能否追平或反超。同分时按已购发展卡数量判定。声望达到 7 或进入最后一轮时，按所选档位验证接下来的完整回合。`gemulator/ai/bruteforce/analysis.py` 中的 `LIMITS` 依次设置搜索手数和限时秒数。归还宝石和选择贵族计入同一个回合。

必胜求解器逐一验证各个首着。某张合法补牌能反证当前首着时，可以结束这一个首着的检查，继续验证其余首着。抽牌结果可见后，可以对每种结果选择不同的归还方式。行动方直接使用自己知道的预留牌，对手的盲预留保留在同级未见牌池中。搜索按一手、两手、三手递进，在最短必胜手数完成首着检查后结束。找到唯一必胜首着时直接执行，有多个时按 MCTS 评分选择。未找到必胜首着时，由 MCTS 选择行动。

三档思考强度的三手验证均为每次最多 10 秒，超时的验证显示「未判定」。已证实的走法仍可用于实战选招。从两手开始，原生 Python 和 EXE 使用多进程，静态版使用 Web Workers 并行验证首着。静态版分段运行同一次搜索，让解释器在段与段之间回收临时内存。搜索工作器上限为环境报告的逻辑核心数的 75%，向下取整。例如 16 核最多使用 12 个工作器。可用工作器少于 2 个时串行验证。原生版可通过 `GEMULATOR_MATE_JOBS` 调低工作进程数，Windows 还受 Python 进程池的 61 进程限制。

复盘使用行动方视角时，检查该玩家能否必胜，并在证明中验证对手应手及未知抽牌。切换到非行动方视角时提供公开信息下的 MCTS 评分。必胜实例路线默认折叠，展开后可查看已证实的首着。达到限时且已有证明时显示「存在必胜路线（因达到限时而未搜索完全）」，尚无证明时显示「未判定」。这些必胜首着显示 `+100.0`，并标记 `forced_win` 和 `mate_depth`。其余走法按 MCTS 评分显示，估值接近上限时显示 `≥99.9`。胜率的 `method` 为 `model`、`forced` 或 `terminal`，分别对应模型估计、已证明必胜和实际终局。

| 思考强度 | 参数值 | 每次搜索的模拟预算 |
| --- | --- | ---: |
| 标准思考 | `standard` | 400 |
| 深度思考 | `strong` | 800 |
| 极限思考 | `extreme` | 1600 |

需要 MCTS 时，落子与复盘共用这三档预算。复盘显示各候选的评分和搜索访问次数。尚未判定胜负且访问 0 次的行动使用执行后的局面估值。需要退币的预留按每种抽牌结果下最好的归还选择估值，再取抽样平均。盲抽估值来自当时可见信息下的牌堆采样。双方胜率按先手、后手、平局排列，局面估值换算时采用约 2% 的平局先验，并随双方估值差增大而降低。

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
| `GET /api/replay-analysis` | 同复盘接口，另可传 `level`、`request_id`，`mode` 默认为 `actions`。返回推荐行动、复盘估值、`win_rate.probabilities` 和行动方的 `mate.attack` 分析 |
| `POST /api/actions` | `revision`、`player_id`、`action`，以及行动所需的 `tokens`、`card_id`、`level`、`payment`、`noble_id` 或 `return_tokens` |
| `POST /api/new-game` | `revision`，可选 `names`、`controllers`、`seed`、`ai_levels`。`null` 或省略种子时使用系统随机源 |
| `POST /api/ai-step` | `revision`，可选 `automatic`。设为 `true` 时仅在自动对局启用后落子 |
| `POST /api/ai-control` | `revision`，以及 `running` 或按席位排列的 `ai_levels` |
| `POST /api/replay-analysis-cancel` | `step`、`viewer`、`level`、`game_id`、`session_id`，可选 `request_id` |
| `GET /api/record/export` | 返回可导入的增量 JSON |
| `POST /api/record/import` | `revision`、`record` |

修改局面的请求可带 `session_id`，用于拒绝服务重启前的操作。`revision` 使用当前 `/api/state` 返回的版本。
