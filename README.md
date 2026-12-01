# 宝石模拟器（gemulator）

双人基础版宝石桌游，支持人人、人机和 AI 自战、操作记录与复盘。原生版使用 Python 标准库和网页界面，静态版使用 PyScript + MicroPython。源码运行需要 Python 3.10+ 和 uv。

## 使用方法

在项目目录执行，使用当前保存的最佳先后手参数启动：

```powershell
uv sync
uv run python main.py
```

启动后自动打开浏览器，也可访问 `http://127.0.0.1:8000`。接口用法见本文的“API 参数”，局域网访问可改用：

```powershell
uv run python main.py --host 0.0.0.0 --port 8000 --ai-params config/ai_params_best.json
```

| 启动参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--host` | `127.0.0.1` | 监听地址，也可用环境变量 `HOST` 设置 |
| `--port` | `8000` | 监听端口，也可用环境变量 `PORT` 设置 |
| `--ai-params` | 源码为 best，EXE 为打包指定的参数 | 覆盖本次运行的 AI 参数 JSON 文件 |
| `--no-browser` | 不启用 | 添加后只启动服务，不自动打开浏览器；无需附加值 |

源码和 EXE 默认均自动打开浏览器；例如运行 `uv run python main.py --no-browser` 可只启动服务。源码默认加载 `config/ai_params_best.json`；例如添加 `--ai-params config/ai_params_runtime.json` 可改用对照参数。端口占用时会自动选择空闲端口，以控制台打印的地址为准。

默认人类先手、AI 后手；网页中点击“新对局”可选择其他对战模式和人类座位。人机对战和 AI 自战默认均暂停，点击“开始自动对局”后 AI 才会自动思考，也可点击“AI 走一步”单步执行。在牌桌右侧控制按钮旁分别调整先手、后手 AI 的思考强度，人类席位不显示此选项。切换立即生效：正在思考的旧任务会取消并按新强度重新计算，自动对局保持原有启停状态；已完成操作的实战强度和评分保持不变。强度会随刷新存档和导出记录保存。

AI 自战可单步推进或开始自动对局，自动推进需要保持网页打开。对局结束后可点击记事序号跳转复盘，并调整复盘思考强度查看卡牌、拿取组合及实际操作的评分。

复盘开启“显示 AI 评分”后，每次跳步完成评分时自动显示“双方胜率估计”。它使用当前行动方的策略参数，将同一次搜索的推荐操作评分换算为双方获胜和平局概率，无需额外模拟对局，也不读取录像的未来结果。终局直接显示真实结果，其他百分比是模型估计。

顶栏点击 ☀️／🌙 切换浅色和深色；默认跟随系统，并在当前浏览器记住手动选择。

顶栏的“导出记录”可下载增量 JSON，静态版和 EXE 可互相导入：开局状态与牌序仅保存一次，后续只存 action，记事在导入时由规则重建，并保留 AI 的实战评分和耗时摘要。参数 ID、默认思考配置和重复候选数在读取时补全。仅支持新版 `schema: 2`。当前对局未结束时需确认覆盖，成功后暂停 AI 并立即从开局进入复盘；取消或文件无效时保留原局。记录含盲抽信息，文件大小上限为 16 MiB。

原生服务在内存中保存对局，刷新网页可继续，退出服务后清空。静态版在当前标签页保存对局，刷新可继续，关闭标签页通常清空。

## 文件简介

| 路径 | 用途 |
| --- | --- |
| `main.py` | 统一 HTTP 服务、桌面启动和 EXE 的 AI 工作进程入口 |
| `gemulator/engine.py`、`gemulator/catalog.py` | 游戏规则和内嵌卡牌数据 |
| `gemulator/storage.py`、`gemulator/api.py` | 内存对局、历史复盘和共用 API |
| `gemulator/ai/` | AI 估值、搜索、策略参数和浏览器 / 原生并行适配 |
| `gemulator/compat/` | CPython 与 MicroPython 兼容层 |
| `config/` | 默认、最佳和历史对照 AI 参数 |
| `static/` | 网页界面；`static/web/` 保存静态版桥接代码与解释器资源 |
| `build_static.py`、`serve_static.py` | 生成静态包、本地预览静态网页 |
| `gemulator.spec` | Windows 单文件 EXE 打包配置 |
| `scripts/`、`tests/` | 辅助脚本和自动化检查 |
| `scripts/calibrate_win_rate.py` | 离线生成两层自对弈数据、拟合并验证胜率换算系数，无第三方依赖 |
| `scripts/benchmark_exact_draws.py` | 离线盲抽枚举实验；`--events blind` 枚举所有盲抽、保留市场样本，`--events all` 同时枚举市场补牌且不使用 worlds，不改变正式 AI |
| `scripts/benchmark_worlds.py` | 比较不同 worlds 和原生工作进程数的搜索耗时；自动冻结代码，每次测量使用新 Python 进程，避免缓存与并发测试干扰 |
| `scripts/benchmark_selfplay.py` | 依次进行各档 AI 自战，冻结代码和参数，记录整局及每步耗时；可恢复未完成的批次 |
| `training/` | 独立的离线训练、对战评估与参数灵敏度工具 |

## 打包方法

### 静态网页

```powershell
uv run python build_static.py
uv run python serve_static.py --directory dist/static --port 8000
```

打开 `http://127.0.0.1:8000` 预览。生成文件为 `dist/static/` 和 `dist/static.zip`，发布时上传静态目录的全部文件，支持网站子目录。请通过 HTTP/HTTPS 访问；解释器资源本地打包，游戏在浏览器中运行。

构建参数：`--output` 指定输出目录，`--params` 指定 AI 参数文件，默认分别为 `dist/static` 和 `config/ai_params_best.json`。例如：

```powershell
uv run python build_static.py --output dist/my-site --params config/ai_params_runtime.json
```

如果缺少解释器资源，先联网执行 `uv run python scripts/vendor_runtime.py`。静态托管应为 `.mjs` 使用 JavaScript MIME，为 `.wasm` 使用 `application/wasm`。更新部署后关闭旧页面并强制刷新。

### Windows EXE

在 Windows 的项目目录执行：

```powershell
uv run --python 3.10 --with pyinstaller==6.22.3 python -m PyInstaller --noconfirm --clean --distpath dist --workpath .artifacts/exe-build gemulator.spec
```

生成 `dist/Gemulator.exe`，可单独复制运行。双击会启动服务并打开浏览器，默认端口为 8000，占用时自动选择空闲端口。按 `Ctrl+C` 或关闭控制台退出服务。

EXE 包含网页、卡牌数据及 spec 指定的 AI 参数，不包含训练程序。在 `gemulator.spec` 中修改以下变量即可选择打包参数：

```python
AI_CONFIG = ROOT / 'config/ai_params_best.json'
```

也可改为 `config/ai_params_runtime.json` 或其他参数文件。文件会以固定名称 `config/ai_params_bundle.json` 收入 EXE，运行时按先后手加载；更换源文件或内容后需要重新打包。打包路径按 spec 所在目录解析，移动项目后仍可使用同一命令。

EXE 支持与源码相同的启动参数，例如 `./dist/Gemulator.exe --no-browser --port 8001`，或用 `--ai-params <文件路径>` 覆盖内置参数。

## AI 参数

### 思考强度

以下为随项目提供的默认配置，实战默认 `strong`，复盘默认 `extreme`。

| 级别 | 网页名称 | 搜索层数 | `worlds` |
| --- | --- | ---: | ---: |
| `fast` | 快速思考 | 1 | 12 |
| `standard` | 标准思考 | 2 | 12 |
| `strong` | 深度思考 | 3 | 12 |
| `extreme` | 极限思考 | 4 | 12 |

一层是一位玩家的完整回合，包含必要的归还和贵族选择。`worlds` 为根据可见信息采样的隐藏局面数量。默认各档均全量搜索、不设时间或节点上限。

### 参数文件与配置

| 文件 | 内容 |
| --- | --- |
| `config/ai_params_best.json` | 当前保存的最佳先后手参数，源码、静态构建及默认 spec 使用 |
| `config/ai_params_runtime.json` | 保留的历史对照参数 |
| `config/ai_params.json` | 完整内置默认参数模板 |

参数 JSON 可以是一个对象（双方共用），或按 `[先手, 后手]` 排列的两个对象。人机对战也按 AI 所在座位加载。未填写的字段使用内置默认值，`levels` 也按档位、字段分别补全；部分配置不会与 best 文件自动合并。如需微调最佳参数，请复制并修改 best 文件。修改文件后，原生服务及使用外部参数文件的 EXE 需要重启；静态版和 EXE 的内置参数需要重新构建才会更新。

新对局的 `ai_params` 也接受上述格式，例如 `[{"gold_value": 1.6}, {"gold_value": 1.2}]`。`GET /api/ai-params` 返回内置默认值；`GET /api/state` 的 `ai_params` 返回本局两席实际配置。

Python 调用可使用 `choose_action(view, level="standard", params=配置)` 或 `analyze_position(view, level="standard", params=配置)`，从 `gemulator.ai` 导入。

原生版与静态版默认均以逻辑核数的 75% 向上取整作为搜索工作进程／Worker 的目标上限，例如 16 个逻辑核默认 12 个；实际数量按任务量调节。原生版可用环境变量 `gemulator_ai_workers` 手动覆盖，上限为逻辑核数，设为 `1` 可关闭并行。PowerShell 示例：`$env:gemulator_ai_workers = "4"`。

默认 12 个样本时，原生二层在候选较多或对手持币较多时启用并行，三、四层在任务足够时并行；一层与简单的二层局面保持串行。

### 完整参数说明

以下覆盖 `AIParams` 的全部 74 个顶层字段，以及每个思考档位的 5 个搜索字段。“代码默认值”与 `config/ai_params.json`、`GET /api/ai-params` 一致；“发布先手值”和“发布后手值”为当前 best 配置在重新构建 EXE、静态网页版时采用的两席参数。

| 版本 | 参数加载入口 | 当前参数来源与打包位置 |
| --- | --- | --- |
| EXE | `gemulator.spec` 的 `AI_CONFIG` | `config/ai_params_best.json` → EXE 内的 `config/ai_params_bundle.json` |
| 静态网页版 | `build_static.py --params` | `config/ai_params_best.json` → `dist/static/params.json` |

发布参数的小数在表中最多显示六位，精确值以 [best 参数文件](config/ai_params_best.json) 为准。源码重启后加载更新的 best；已有 EXE、静态站点的内置参数需要重新构建才会更新。更换打包配置、运行时覆盖参数或导入其他对局记录后，以该局 `/api/state` 返回的 `ai_params[0]`（先手）和 `ai_params[1]`（后手）为准；静态版可通过 `await Gemulator.getState()` 读取同样信息。

除另有说明外，数值须为非负有限数，允许小数；标为整数的字段不接受小数或布尔值。排名权重须为非空的非负有限数数组，按目标价值降序逐项加权，数组以外的目标不计入该项；未知字段会被拒绝。参数不会改变 15 分触发最后一轮、10 枚持币上限等游戏规则；胜率换算字段只影响复盘显示。

#### 搜索与采样

`<级别>` 为 `fast`、`standard`、`strong` 或 `extreme`，表中搜索层数和样本数的四个值也按此顺序排列。

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `levels` | 见上方思考强度表 | 见上方思考强度表 | 见上方思考强度表 | 四个档位的搜索配置对象，可以只填写需要覆盖的档位和字段 |
| `levels.<级别>.depth` | 分别为 `1`、`2`、`3`、`4` | `1` / `2` / `3` / `4` | `1` / `2` / `3` / `4` | 搜索层数，正整数；一位玩家的完整回合为一层，终局战术探测可能继续检查强制应对 |
| `levels.<级别>.worlds` | 各档均为 `12` | 各档均为 `12` | 各档均为 `12` | 隐藏局面采样数，正整数；覆盖未知牌序和盲抽预留，不读取实际隐藏信息 |
| `levels.<级别>.seconds` | `null` | `null` | `null` | 搜索时间预算，单位秒，正有限数或 `null`；`null` 不限时，预算不等于整个请求的硬超时 |
| `levels.<级别>.beam` | `null` | `null` | `null` | 内部节点保留的候选宽度，正整数或 `null`；`null` 启用全量搜索，设置整数则启用只搜索部分候选的束搜索 |
| `levels.<级别>.roots` | `null` | `null` | `null` | 束搜索进入更深层时保留的根行动数，正整数或 `null`；`null` 不限制，`beam=null` 时此字段不生效 |
| `sampling_seed` | `null` | `null` | `null` | AI 采样种子，整数或 `null`；`null` 根据已知局面稳定生成，与新对局 `seed` 和实际洗牌随机源独立 |
| `max_nodes` | `null` | `null` | `null` | 搜索节点预算，正整数或 `null`；`null` 不限制 |

#### 声望与永久加成

设 `P` 为双方最高声望，声望权重为 `score_weight_base + min(score_weight_growth_cap, P × score_weight_growth)`。长期收益的阶段系数为 `max(phase_scale_floor, 1 − P / phase_score_scale)`，同时作用于已有永久加成和新增颜色的价值。

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `score_weight_base` | `9.5` | `4` | `4` | 每点已有声望、目标卡牌声望及预期贵族声望的基础权重 |
| `score_weight_growth` | `0.27` | `0.198614` | `0.245004` | 双方最高声望每增加一点时，声望权重的增长量 |
| `score_weight_growth_cap` | `4.0` | `6.460073` | `4.672063` | 声望权重在基础值之上最多增加的数值 |
| `phase_scale_floor` | `0.28` | `0.50993` | `0.601762` | 长期收益阶段系数的下限，范围为 `0` 到 `1` |
| `phase_score_scale` | `22.0` | `15` | `20.706537` | 长期收益随声望衰减的尺度，必须大于零；越大则衰减越慢 |
| `discount_value` | `4.5` | `10` | `8.076158` | 同色第一枚永久加成的基础收益，再乘阶段系数 |
| `discount_decay` | `0.38` | `0.364585` | `0.370719` | 同色永久加成的边际递减系数；第 `k+1` 枚的基础收益为 `discount_value / (1 + k × discount_decay)` |
| `discount_count_cap` | `7` | `7` | `7` | 每色最多计入已有永久加成收益的枚数，非负整数；不限制实际购牌折扣 |
| `opponent_value_weight` | `1.0` | `1.066717` | `0.729102` | 非终局局面分为自身估值减去此权重乘以对手估值 |

#### 新增颜色与牌面需求

这些参数估计卡牌提供的新增永久加成价值，用于目标潜力和搜索排序。

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `color_base_value` | `3.8` | `4.673389` | `5.643891` | 新增一枚某色永久加成的基础颜色收益 |
| `color_demand_weight` | `1.8` | `1.544317` | `3.13763` | 市场及自身预留卡的该色平均需求对新增颜色收益的权重 |
| `color_noble_weight` | `3.0` | `2.115077` | `3.191787` | 该色尚缺贵族需求对新增颜色收益的权重；越接近满足贵族要求，贡献越大 |
| `color_redundancy_start` | `2` | `2` | `3` | 已有同色永久加成超过此数量后，开始降低新增颜色收益，非负整数 |
| `color_redundancy_decay` | `0.45` | `0.284346` | `0.104482` | 颜色收益分母为 `1 + max(0, 已有同色加成 − color_redundancy_start) × 此系数` |
| `demand_cost_cap` | `3` | `5` | `4` | 估计颜色需求时，每张卡折扣后该色费用的截断上限，非负整数 |
| `demand_point_weight` | `0.12` | `0.322493` | `0.195566` | 每卡颜色需求乘以 `1 + 卡牌声望 × 此系数`，让高分卡的需求贡献更大 |

#### 贵族目标

贵族距离为尚缺永久加成的总数，完成比例为 `1 − 距离 / 贵族总需求`。单个贵族的价值为竞争倍率乘以 `noble_progress_value × 完成比例 ** noble_progress_power + noble_distance_value / (距离 + noble_distance_offset)`，再按排名权重计入局面。

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `noble_ahead_multiplier` | `1.0` | `1` | `1` | 自身贵族距离小于或等于对手时的竞争倍率 |
| `noble_behind_multiplier` | `0.7` | `0.830912` | `0.657874` | 自身贵族距离大于对手时的竞争倍率 |
| `noble_progress_value` | `10.0` | `13.19303` | `16.341562` | 贵族完成比例项的收益系数 |
| `noble_progress_power` | `3.0` | `2.513121` | `1.862021` | 贵族完成比例的指数；增大后更集中奖励接近完成的目标 |
| `noble_distance_value` | `7.0` | `4.877392` | `7.392572` | 贵族距离倒数项的收益系数 |
| `noble_distance_offset` | `1.0` | `1` | `1` | 贵族距离分母的偏移，必须大于零 |
| `noble_rank_weights` | `[1.0, 0.35, 0.12]` | `[1, 0.674827, 0.135321]` | `[1, 0.624941, 0.112775]` | 贵族价值从高到低排序后的各名次权重 |
| `noble_purchase_progress` | `1.2` | `1.560734` | `0.783845` | 购买目标卡若能减少某贵族的距离，额外增加 `此系数 / max(1, 距离)` 的目标收益，多个贵族可累加 |

#### 购牌距离与目标潜力

购牌距离 `ETA` 是预计收集回合数加一次购买，当前即可购买时为 `1`，并考虑同色拿两枚、库存短缺和持币容量。目标潜力为 `目标收益 / ETA ** target_eta_power`，其中目标收益包含卡牌声望、新增颜色和贵族推进。

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `collection_rate_cap` | `2.6` | `2.291294` | `2.171202` | 估计每回合有效收集量的上限，范围为 `1` 到 `3`；同时受库存支持的合法拿取数量限制 |
| `eta_shortage_penalty` | `0.8` | `1.59708` | `0.302721` | 缺少数量超过当前库存时，每枚短缺增加的购牌距离 |
| `eta_capacity_penalty` | `1.8` | `1.977099` | `3.496309` | 卡牌折扣后总费用超过十枚时，每枚超额费用增加的购牌距离 |
| `target_eta_power` | `1.4` | `1.809017` | `0.873065` | 目标潜力中购牌距离的指数；越大越偏好近期可购买的目标 |
| `target_rank_weights` | `[0.45, 0.15, 0.05]` | `[0.210137, 0.153554, 0.02515]` | `[0.374551, 0.139324, 0.024836]` | 市场和自身预留目标按潜力排序后的各名次权重，可延长数组以计入更多目标 |

#### 持币与预留成本

每色普通宝石的持有收益为 `min(数量, token_soft_cap) × token_value + max(0, 数量 − token_soft_cap) × excess_token_value`。每张预留的占位成本为 `min(reserve_penalty_cap, reserve_penalty_base + ETA × reserve_penalty_eta)`。

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `token_soft_cap` | `3` | `4` | `4` | 每色普通宝石收益的分界数量，非负整数；与十枚持币上限无关 |
| `token_value` | `0.38` | `1.128136` | `0.862612` | 每色分界数量以内，每枚普通宝石的直接持有收益 |
| `excess_token_value` | `0.05` | `0.069474` | `0.034178` | 每色超过分界数量后，每枚普通宝石的直接持有收益 |
| `gold_value` | `1.25` | `1.691793` | `1.258225` | 每枚持有金币的直接收益，也用于末层资源排序提示 |
| `reserve_penalty_cap` | `3.5` | `4.317402` | `2.673332` | 每张预留卡的占位成本上限 |
| `reserve_penalty_base` | `0.35` | `0.812626` | `0.469899` | 每张预留卡的基础占位成本 |
| `reserve_penalty_eta` | `0.38` | `0.230371` | `0.133805` | 预留卡购牌距离对占位成本的系数，越大越惩罚遥远目标 |
| `reserve_full_penalty` | `0` | `4` | `0.55` | 满三个预留槽时，在逐张占位成本之外额外惩罚 |

#### 达标威胁与终局

下表的“可达声望”指当前持币可购买的最佳目标完成购买后的声望，包含可能获得的贵族分。达标威胁属于局面估值；确定胜负则使用终局值，平局为 `0`。

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `winning_threat_bonus` | `150.0` | `275.95143` | `246.608146` | 可达声望至少为 15 时的基础威胁收益 |
| `winning_threat_surplus` | `16.0` | `9.169989` | `4.013736` | 可达声望超过 15 后，每多一分增加的威胁收益 |
| `near_win_min_points` | `12` | `12` | `12` | 可达声望未满 15 时，开始计算接近达标收益的门槛，非负整数 |
| `near_win_base_points` | `11` | `11` | `11` | 接近达标收益的基准分，非负整数；收益为 `(可达声望 − 此值) × near_win_point_value` |
| `near_win_point_value` | `3.0` | `4.282073` | `8` | 接近达标时，超过基准分的每分收益 |
| `tactical_min_points` | `7` | `7` | `7` | 启动达标购牌探测及相关防守检查的当前声望下限，非负整数；最后一轮的最终回应不受此门槛限制 |
| `terminal_value` | `100000.0` | `100000` | `100000` | 确定胜利取正、失败取负的终局基准值，必须大于 `terminal_threshold` |
| `terminal_threshold` | `90000.0` | `90000` | `90000` | 将评分识别为确定胜负的界限，须大于零且小于 `terminal_value`；普通局面估值应保持在此界限以内 |
| `terminal_point_value` | `30.0` | `30` | `30` | 终局时，自身与对手声望差对终局值的附加权重 |
| `world_value_scale` | `60.0` | `37.938446` | `61.804999` | 多个隐藏局面用 `tanh` 压缩汇总的尺度，并用于根搜索窗口换算，必须大于零，胜率模型复用此尺度归一化 |

#### 胜率换算

胜率使用同一步的公开局面。按先后手各自的策略参数分别计算双方的局面估值 `v0`、`v1`，隐藏预留用同一批样本取平均。设两席的 `world_value_scale` 分别为 `c0`、`c1`，先手优势为 `s = (tanh(v0/c0) − tanh(v1/c1)) / 2`。先手配置中的三个字段作为共享校准系数 `k`、`b`、`d`。令 `z = k × s + b`，先手胜率为 `sigmoid(z − d)`，后手胜率为 `sigmoid(−z − d)`，剩余概率为平局。`sigmoid(x) = 1 / (1 + exp(−x))`。

同一步两种视角共用这组概率。两席预留都公开时，复盘全量搜索完成后若给出一致的终局尺度信号，会用 `s = +1` 或 `−1` 换算搜索估计。若当前可买一张牌确保获胜，或只剩最后一手且结果可按规则确定，则直接显示确定的结果。胜率系数仅用于显示，由 `scripts/calibrate_win_rate.py` 在策略参数确定后独立拟合。

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `win_rate_advantage_weight` | `5.0` | `3.493755` | `3.493755` | 归一化优势的影响系数 `k`，须大于零，校准范围 `[0.05, 16]` |
| `win_rate_score_bias` | `0.0` | `0.577343` | `0.577343` | 先手方向的偏置 `b`，允许负有限数，校准范围 `[-8, 8]` |
| `win_rate_draw_margin` | `0.01` | `0.015703` | `0.015703` | 平局区间宽度 `d`，非负有限数，零表示不预测平局，校准范围 `[0, 4]` |

#### 无进展与重复局面

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `no_progress_penalty` | `6.0` | `3.941746` | `11.877876` | 完整行动后牌面和资源没有实质改变时的惩罚，例如拿取后原样归还 |
| `repetition_penalty` | `4.0` | `3.535136` | `2.63026` | 回到近期相同行动方、相同公开局面时的惩罚系数，乘以该局面在近期历史中出现的次数 |
| `path_cycle_penalty` | `6.0` | `6` | `6` | 束搜索遇到当前搜索路径中的重复局面时，按 `此值 × (1 + 已出现次数)` 施加惩罚并截断；全量搜索不使用此截断 |
| `recent_history_window` | `24` | `24` | `24` | 服务从最近多少条历史局面记录中提取重复信息，含当前记录，正整数 |
| `recent_position_limit` | `12` | `12` | `12` | 上述窗口中最多保留的公开行动阶段局面数，正整数；Python 直接调用也可传入 `recent_positions` |

#### 同分偏好与搜索排序

同分偏好用于最终评分相同的行动；排序提示用于决定先搜索哪个分支。全量搜索下，排序提示不删去合法分支。

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `tie_action_order` | `["take", "buy", "reserve", "pass", "return_tokens", "choose_noble"]` | `["take", "buy", "reserve", "pass", "return_tokens", "choose_noble"]` | `["take", "buy", "reserve", "pass", "return_tokens", "choose_noble"]` | 同分时行动类型的优先顺序，越靠前越优先；须恰好包含这六种行动各一次。同类预留还比较目标潜力 |
| `ordering_token_offset` | `2.0` | `2` | `2` | 拿取排序提示中，普通宝石权重为 `该色价值 / (此值 + 已有同色持币数)`，必须大于零；提示计算拿取减归还的净变化 |
| `ordering_winning_buy` | `4` | `4` | `4` | 购买后声望达到 15 的行动排序优先级，整数，可为负数；以下排序优先级均为数值越大越优先 |
| `ordering_block_reserve` | `3` | `3` | `3` | 预留对手当前可购买的达标目标时的排序优先级，整数，可为负数 |
| `ordering_buy` | `2` | `2` | `2` | 普通购买的排序优先级，整数，可为负数 |
| `ordering_take` | `1` | `1` | `1` | 拿取宝石的排序优先级，整数，可为负数 |
| `ordering_reserve` | `0` | `0` | `0` | 普通预留的排序优先级，整数，可为负数 |
| `ordering_other` | `-1` | `-1` | `-1` | 其他行动的排序优先级，整数，可为负数 |
| `killer_move_count` | `2` | `2` | `2` | 按剩余深度、行动方分组，记录新剪枝动作时保留的旧动作数，正整数；用于后续优先尝试 |

#### 束搜索付款与防守

以下字段仅在 `levels.<级别>.beam` 为正整数时生效，默认全量搜索不使用。防守行动通过替换已选候选进入搜索，仍包含在候选宽度内，并保留排名第一的候选。

| 字段 | 代码默认值 | 发布先手值 | 发布后手值 | 含义与限制 |
| --- | --- | --- | --- | --- |
| `payment_color_candidates` | `2` | `2` | `2` | 为保留高价值普通宝石而尝试金币替付的颜色数，正整数；全量搜索枚举所有合法付款 |
| `defense_min_beam` | `5` | `5` | `5` | 启用防守替换所需的内部候选宽度下限，正整数 |
| `defense_min_width` | `2` | `2` | `2` | 启用防守替换所需的当前候选宽度下限，正整数；当前宽度可能来自内部 `beam` 或根 `roots` |
| `defense_max_eta` | `2.0` | `2` | `2` | 将对手可达 15 分的市场目标视为应拦截威胁时，允许的购牌距离上限 |
| `defense_wide_width` | `9` | `9` | `9` | 当前候选宽度达到此值时，使用宽搜索的防守替换名额，正整数 |
| `defense_wide_slots` | `2` | `2` | `2` | 宽度达到 `defense_wide_width` 时最多替换的防守目标数，正整数 |
| `defense_narrow_slots` | `1` | `1` | `1` | 宽度未达到 `defense_wide_width` 时最多替换的防守目标数，正整数 |

## API 参数

原生服务提供 HTTP API；静态版通过浏览器的 `Gemulator.request` 调用相同业务接口，不提供 HTTP 游戏后端。读取静态局面可在控制台执行 `await Gemulator.getState()`。

### 通用约定

- 玩家 ID：`0` 为先手，`1` 为后手；`viewer` 仅指定查看视角。
- 颜色：`white`、`blue`、`green`、`red`、`black`、`gold`；数量使用整数。
- POST 请求使用 `Content-Type: application/json`。除取消评分外，均须传最新 `revision`，建议同时传当前 `session_id`。
- `step` 为复盘操作序号，`0` 是开局，`1` 是首个操作完成后，最大为 `history_length`。
- 常见错误：`400` 规则错误或无效 JSON，`409` 版本过期或任务失效，`422` 参数错误；错误正文为 `{"detail": "..."}`。

### 接口列表

| 方法与路径 | 参数与用途 |
| --- | --- |
| `GET /api/state` | 可选 `viewer=0/1`，获取当前可见局面 |
| `GET /api/ai-params` | 无参数，获取完整内置默认 AI 配置 |
| `GET /api/replay` | 可选 `step`（默认 0）、`viewer`、`game_id`、`session_id`，获取历史局面 |
| `GET /api/replay-analysis` | 同复盘参数；返回操作评分及同步换算的胜率，`mode` 可省略或设为 `actions`；`level` 支持四个档位，默认 `extreme`；可传 `request_id` 用于取消 |
| `POST /api/new-game` | `revision` 必填；可选 `names`、`controllers`、`ai_levels`、`ai_params`、`seed`、`session_id` |
| `POST /api/actions` | `revision`、`player_id`、`action` 必填，其余按行动类型提供 |
| `POST /api/ai-step` | `revision` 必填；可选 `session_id`、`automatic`（默认 `false`），执行当前 AI 完整回合 |
| `POST /api/ai-control` | `revision` 必填；`running`、`ai_levels` 至少传一个；可选 `session_id`，调整自动对局开关或两席思考强度 |
| `POST /api/replay-analysis-cancel` | `step`、`viewer`、`level`、`game_id`、`session_id` 必填，可选 `request_id` |
| `GET /api/record/export` | 导出增量 JSON（`schema: 2`）：`initial` 开局、`actions` 操作、两席配置和可选的 `ai_decisions` 摘要 |
| `POST /api/record/import` | `revision`、`record` 必填，可选 `session_id`；`record` 为导出的完整 JSON 对象，校验后覆盖对局并暂停 AI |

`/api/state` 返回 `bank`、`market`、`players`、`nobles`、`legal_actions`、`phase`、`log`、`revision` 等字段，隐藏对手盲抽预留和牌堆顺序。卡牌包含 `id`、`level`、`bonus`、`points`、`cost`。省略 `viewer` 时，人机对局默认使用人类视角，其余使用当前行动玩家视角；复盘默认使用历史行动方。

复盘评分中的 `actions` 是完整操作评分，`cards` 是卡牌评分，`decks` 是盲抽期望评分，`take_options` 是拿取组合评分，`actual_operation` 是实际下一步及评分。`win_rate.probabilities` 统一按 `[先手获胜概率, 后手获胜概率, 平局概率]` 返回，三者之和为 1。`method` 区分 `symmetric_score_conversion`（公开盘面估计）、`sampled_endgame`（搜索样本中的终局信号）、`forced_result`（公开信息下可确认的终局）和 `terminal`（已结束）。估计结果的 `scores` 按 `[先手局面估值, 后手局面估值]` 排列，`signal` 是用于换算的先手优势。

`request_id` 为 1–100 字符的可选请求标识，读取与取消时使用同一值。

### 新对局参数

| 字段 | 说明 |
| --- | --- |
| `names` | 两个玩家名称，每个 1–20 字符，默认 `["玩家一", "玩家二"]` |
| `controllers` | 两席控制方式，`human` 或 `ai`，默认 `["human", "ai"]`（人类先手） |
| `ai_levels` | 按先后手排列的两个 AI 级别，默认 `["strong", "strong"]` |
| `ai_level` | 兼容旧接口的共用级别；同时传入时以 `ai_levels` 为准 |
| `ai_params` | 共用参数对象或两席参数列表；省略时使用服务配置 |
| `seed` | 整数用于复现开局；省略或 `null` 使用系统随机源洗牌 |

例如新建 AI 先手、人类后手的对局，`revision` 应替换为当前值：

```json
{
  "revision": 1,
  "names": ["宝石 AI", "我"],
  "controllers": ["ai", "human"],
  "ai_levels": ["standard", "strong"]
}
```

### 行动参数

以下字段与 `revision`、`player_id` 一起提交到 `/api/actions`，卡牌和贵族 ID 从当前局面读取。

| `action` | 参数 |
| --- | --- |
| `take` | `tokens`：取三种异色各一枚；库存不足三色时取现有每色一枚。同色取两枚要求该色库存至少 4 枚 |
| `buy` | `card_id`；可选 `payment`，省略时优先支付普通宝石，再用金币补齐 |
| `reserve` | `card_id` 预留公开牌，或 `level=1/2/3` 盲抽 |
| `return_tokens` | `tokens`：单独归还超额宝石 |
| `choose_noble` | `noble_id`：选择贵族 |
| `pass` | 仅在没有可用行动时跳过 |

`take` 和 `reserve` 可携带 `return_tokens`，一次性完成获得与归还；归还数必须恰好等于超过十枚的数量，可以包含刚获得的币。`payment`、`tokens`、`return_tokens` 均为颜色到数量的对象，如 `{"blue": 2, "gold": 1}`。

`/api/ai-step` 的 `automatic=true` 要求已开启自动对局；`false` 允许暂停时单步执行。`/api/ai-control` 的 `running=true/false` 分别表示开始或暂停，`ai_levels` 按 `[先手, 后手]` 传入，例如 `["fast", "extreme"]`。仅调整强度时可省略 `running`，保留自动对局开关；更新会取消当前 AI 搜索，旧结果不能落子。接口返回最新局面及 `revision`，不增加操作记录。`ai_params` 策略系数不受强度切换影响。
