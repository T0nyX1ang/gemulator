# 宝石模拟器（gemulator）

双人基础版宝石桌游，支持人人、人机和 AI 自战、操作记录与复盘。原生版使用 Python 标准库和网页界面，静态版使用 PyScript + MicroPython。源码运行需要 Python 3.10+ 和 uv。

## 使用方法

在项目目录执行，使用当前保存的最佳先后手参数启动：

```powershell
uv sync
uv run python main.py
```

打开 `http://127.0.0.1:8000`。接口用法见本文的“API 参数”，局域网访问可改用：

```powershell
uv run python main.py --host 0.0.0.0 --port 8000 --ai-params config/ai_params_best.json
```

| 启动参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--host` | `127.0.0.1` | 监听地址，也可用环境变量 `HOST` 设置 |
| `--port` | `8000` | 监听端口，也可用环境变量 `PORT` 设置 |
| `--ai-params` | 源码为 best，EXE 为打包指定的参数 | 覆盖本次运行的 AI 参数 JSON 文件 |
| `--open-browser` | 源码关闭，EXE 开启 | 启动后自动打开浏览器 |
| `--no-browser` | — | 只启动服务，关闭自动打开浏览器 |

运行 `uv run python main.py --open-browser` 可使用桌面启动方式。源码默认加载 `config/ai_params_best.json`；例如添加 `--ai-params config/ai_params_runtime.json` 可改用对照参数。端口占用时会自动选择空闲端口，以控制台打印的地址为准。

网页中点击“新对局”选择对战模式、人类座位及双方 AI 强度。AI 自战可单步推进或开始自动对局，自动推进需要保持网页打开。对局结束后可点击记事序号跳转复盘，并调整复盘思考强度查看卡牌、拿取组合及实际操作的评分。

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
| `fast` | 快速思考 | 1 | 1 |
| `standard` | 标准思考 | 2 | 2 |
| `strong` | 深度思考 | 3 | 3 |
| `extreme` | 极限思考 | 4 | 3 |

一层是一位玩家的完整回合，包含必要的归还和贵族选择。`worlds` 为根据可见信息采样的隐藏局面数量。默认各档均全量搜索、不设时间或节点上限。

### 参数文件与配置

| 文件 | 内容 |
| --- | --- |
| `config/ai_params_best.json` | 当前保存的最佳先后手参数，源码、静态构建及默认 spec 使用 |
| `config/ai_params_runtime.json` | 保留的历史对照参数 |
| `config/ai_params.json` | 完整内置默认参数模板 |

参数 JSON 可以是一个对象（双方共用），或按 `[先手, 后手]` 排列的两个对象。人机对战也按 AI 所在座位加载。未填写的字段使用内置默认值；如需微调最佳参数，请复制并修改 best 文件。

部分字段说明如下，完整字段可直接查看 `config/ai_params.json`。

| 字段 | 作用 |
| --- | --- |
| `levels.<级别>.depth` | 搜索层数，正整数 |
| `levels.<级别>.worlds` | 隐藏局面样本数，正整数 |
| `levels.<级别>.seconds` | 思考秒数上限，`null` 表示不限时 |
| `levels.<级别>.beam` / `roots` | 后续分支 / 根候选上限，`null` 表示不限制 |
| `max_nodes` | 节点上限，`null` 表示不限制 |
| `sampling_seed` | AI 采样种子，整数或 `null` |
| `score_weight_base` | 声望基础权重 |
| `discount_value` | 永久加成权重 |
| `opponent_value_weight` | 对手局面价值权重 |
| `gold_value` | 持有金币的估值权重 |
| `repetition_penalty` | 重复局面惩罚 |

新对局的 `ai_params` 也接受上述格式，例如 `[{"gold_value": 1.6}, {"gold_value": 1.2}]`。`GET /api/ai-params` 返回内置默认值；`GET /api/state` 的 `ai_params` 返回本局两席实际配置。

Python 调用可使用 `choose_action(view, level="standard", params=配置)` 或 `analyze_position(view, level="standard", params=配置)`，从 `gemulator.ai` 导入。

原生并行进程上限由环境变量 `gemulator_ai_workers` 设置，默认最多 8 个；设为 `1` 可关闭并行。PowerShell 示例：`$env:gemulator_ai_workers = "4"`。静态版自动以逻辑核数约 75% 为计算 Worker 目标数量。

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
| `GET /api/replay-analysis` | 同复盘参数，另可传 `level`（默认 `extreme`）和 `request_id`，获取操作评分 |
| `POST /api/new-game` | `revision` 必填；可选 `names`、`controllers`、`ai_levels`、`ai_params`、`seed`、`session_id` |
| `POST /api/actions` | `revision`、`player_id`、`action` 必填，其余按行动类型提供 |
| `POST /api/ai-step` | `revision` 必填；可选 `session_id`、`automatic`（默认 `false`），执行当前 AI 完整回合 |
| `POST /api/ai-control` | `revision`、`running` 必填；可选 `session_id`，开启或暂停自动对局 |
| `POST /api/replay-analysis-cancel` | `step`、`viewer`、`level`、`game_id`、`session_id` 必填，可选 `request_id` |
| `GET /api/record/export` | 导出增量 JSON（`schema: 2`）：`initial` 开局、`actions` 操作、两席配置和可选的 `ai_decisions` 摘要 |
| `POST /api/record/import` | `revision`、`record` 必填，可选 `session_id`；`record` 为导出的完整 JSON 对象，校验后覆盖对局并暂停 AI |

`/api/state` 返回 `bank`、`market`、`players`、`nobles`、`legal_actions`、`phase`、`log`、`revision` 等字段，隐藏对手盲抽预留和牌堆顺序。卡牌包含 `id`、`level`、`bonus`、`points`、`cost`。省略 `viewer` 时，人机对局默认使用人类视角，其余使用当前行动玩家视角；复盘默认使用历史行动方。

复盘评分中的 `actions` 是完整操作评分，`cards` 是卡牌评分，`decks` 是盲抽期望评分，`take_options` 是拿取组合评分，`actual_operation` 是实际下一步及评分。`request_id` 为 1–100 字符的可选请求标识，读取与取消时使用同一值。

### 新对局参数

| 字段 | 说明 |
| --- | --- |
| `names` | 两个玩家名称，每个 1–20 字符，默认 `["玩家一", "玩家二"]` |
| `controllers` | 两席控制方式，`human` 或 `ai`，默认 `["human", "human"]` |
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

`/api/ai-step` 的 `automatic=true` 要求已开启自动对局；`false` 允许暂停时单步执行。`/api/ai-control` 的 `running=true/false` 分别表示开始或暂停。
