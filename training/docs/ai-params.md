# AI 策略参数



策略参数集中在 [`gemulator/ai/params.py`](../../gemulator/ai/params.py) 的不可变 `AIParams` 中。完整默认配置见 [`config/ai_params.json`](../../config/ai_params.json)，也可通过 `GET /api/ai-params` 获取。估值、购牌距离、贵族争夺、资源与预留、重复惩罚、同分偏好、行动排序和各档搜索配置均使用同一个参数对象。



默认值沿用提取前的策略：fast / standard / strong / extreme 分别搜索 1 / 2 / 3 / 4 层，隐藏样本数为 1 / 2 / 3 / 3，均全量且不限时。15 分终局、10 枚币上限、贵族分数、合法拿取和付款等游戏规则不属于策略参数；缓存容量、并行调度阈值及浮点容差仍由实现管理。



## Python 传入



在 `choose_action` 和 `analyze_position` 中使用同一个关键字 `params`，可传 `AIParams` 或部分配置字典。未指定字段使用默认值；`levels` 内也逐档、逐字段补全。



```python

from gemulator.ai import choose_action, analyze_position

from gemulator.ai.params import AIParams

from gemulator.engine import new_game, snapshot



view = snapshot(new_game(), 0)

params = AIParams.from_dict({

    "gold_value": 1.6,

    "opponent_value_weight": 1.1,

    "repetition_penalty": 6.0,

    "levels": {"extreme": {"depth": 4, "worlds": 3}},

})

decision = choose_action(view, "extreme", params=params)

review = analyze_position(view, "extreme", params=params)

```



也可直接使用 `AIParams(gold_value=1.6)`，或用标准库 `dataclasses.replace(params, gold_value=1.8)` 得到另一份配置。参数不会修改全局默认值或调用方的字典；同一进程可交错运行多份策略。



从 JSON 文件读取：



```python

import json

from pathlib import Path



params = AIParams.from_dict(json.loads(

    Path("config/ai_params.json").read_text(encoding="utf-8")

))

decision = choose_action(view, "strong", params=params)

```



JSON 文件是可编辑、可导出的参数模板；修改后需读取并传入，服务启动时不会自动读取它。不传 `params` 时保持原有调用方式。既有的 `seed`、`time_limit`、`max_nodes` 调试关键字仍可使用，显式非空值优先于配置中的 `sampling_seed`、所选档位的 `seconds` 和 `max_nodes`。



## 网页服务加载训练结果



训练的 `best-params.json` 包含 `[先手参数, 后手参数]`，可以直接作为服务默认参数。当前最佳快照也保存在 [`config/ai_params_best.json`](../../config/ai_params_best.json)，对应 `evolution-champion-opponent43` 第 25 代冠军（模型 ID `65a1214cbf7d…`），与当前 EXE 内置参数一致。项目中的 `config/ai_params_runtime.json` 继续保留旧参数供对照。



```powershell

uv run python main.py --host 0.0.0.0 --port 8000 --ai-params config/ai_params_best.json

```



参数在启动时加载一次，作用于初始牌局及之后省略 `ai_params` 的新对局；网页正常重新开局也会继续使用这份配置。人机对战按照 AI 所在的先手或后手座位选择参数。显式通过新对局接口传入 `ai_params` 时，使用该局提供的配置。更新文件后，需要重启服务才能更新服务默认参数。



两层训练对应 `standard`（标准思考）；在其他档位也能使用这组估值参数，但它们在不同搜索深度下的胜率需要另外评测。实际生效配置见 `GET /api/state` 的 `ai_params`；`GET /api/ai-params` 仍返回内置参数模板。



`--ai-params` 同样接受单份共享参数对象。路径、JSON 或参数内容无效时，服务在监听端口前报错退出。`--host`、`--port` 可以覆盖原有的 `HOST`、`PORT` 环境变量。



## HTTP 与双席对战



`POST /api/new-game` 增加可选的 `ai_params`：一个配置对象供双方共用；两个配置对象组成的列表按先手、后手分别设置。`null` 使用服务默认配置，列表中的 `null` 使用内置默认配置。`ai_levels` 继续负责选择各座位使用哪一档。



```json

{

  "revision": 1,

  "controllers": ["ai", "ai"],

  "ai_levels": ["strong", "strong"],

  "ai_params": [

    {"gold_value": 1.6, "opponent_value_weight": 1.1},

    {"gold_value": 1.2, "opponent_value_weight": 0.9}

  ]

}

```



`GET /api/state` 及复盘局面的 `ai_params` 返回两席完整配置。策略在一局历史内固定：网页实战、必要归还/贵族选择、并行进程和复盘均使用历史行动玩家对应的配置。复盘选择另一档强度时，使用这份配置中该档的搜索设置；查看对手视角只改变已知信息，不更换行动方策略。重新开局清除旧任务和评分缓存。



需要让自行创建的服务默认使用一套参数时：



```python

from main import create_server

from gemulator.storage import GameStore



store = GameStore(ai_params=params)  # 也接受 [先手配置, 后手配置]

with create_server(store=store) as server:

    server.serve_forever()

```



后续新对局若省略 `ai_params`，使用创建 `GameStore` 时的默认配置。非法字段、类型、非有限数和无效搜索配置在执行前被拒绝，HTTP 返回 422，原对局不变。



## 参数含义



全部默认数值以 JSON 模板为准。除行动排序的整数优先级外，权重须非负且有限；分母相关参数须大于零。整数数量参数不接受布尔值或小数。排名权重列表可调整长度，例如增加第四个目标的权重。



| 参数 | 含义 |

| --- | --- |

| `levels.<档位>.depth` | 一位玩家的完整回合为一层 |

| `levels.<档位>.worlds` | 从已知信息采样的隐藏局面数量 |

| `levels.<档位>.seconds` | 思考预算秒数；`null` 不限时，显式预算可退回已完成的比较结果 |

| `levels.<档位>.beam`、`roots` | 内部、根候选宽度；默认均为 `null`，保留全部分支 |

| `sampling_seed` | AI 隐藏局面采样种子；`null` 按已知局面稳定生成。与实际卡牌洗牌独立 |

| `max_nodes` | 可选诊断节点预算；`null` 不限制 |

| `score_weight_base`、`score_weight_growth`、`score_weight_growth_cap` | 声望权重 = 基础值 + min(增长上限，双方最高声望 × 增长率) |

| `phase_scale_floor`、`phase_score_scale` | 长期收益的阶段系数 = max(下限，1 − 双方最高声望 / 阶段尺度) |

| `discount_value`、`discount_decay`、`discount_count_cap` | 永久加成的基础收益、同色边际递减、最多计入的枚数 |

| `opponent_value_weight` | 局面分 = 自身估值 − 此权重 × 对手估值 |

| `color_base_value`、`color_demand_weight`、`color_noble_weight` | 某色新增加成的基础、可见卡需求、贵族需求收益 |

| `color_redundancy_start`、`color_redundancy_decay` | 同色已有加成从何时开始、以多快速度降低新增颜色收益 |

| `demand_cost_cap`、`demand_point_weight` | 市场颜色需求中每卡费用截断值、卡牌声望加权系数 |

| `noble_ahead_multiplier`、`noble_behind_multiplier` | 贵族收集距离领先或并列、落后时的收益倍率 |

| `noble_progress_value`、`noble_progress_power` | 贵族完成比例的收益与指数 |

| `noble_distance_value`、`noble_distance_offset` | 贵族距离收益 = 前者 / (尚缺加成数 + 后者) |

| `noble_rank_weights` | 贵族目标按价值降序后的各名次权重 |

| `noble_purchase_progress` | 购买一张卡减少贵族距离的额外收益系数 |

| `collection_rate_cap` | 预计每回合有效收集速度上限，须在 1 至 3 之间；仍受合法库存拿取数量约束 |

| `eta_shortage_penalty`、`eta_capacity_penalty` | 购牌距离中库存不足、所需持币超上限的代价 |

| `target_eta_power` | 目标潜力 = 目标收益 / 购牌距离的此指数次幂；实战与复盘共用 |

| `target_rank_weights` | 目标潜力排序后，计入总估值的各名次权重 |

| `token_soft_cap`、`token_value`、`excess_token_value` | 每色持币的收益分界、分界以内和以外的边际收益 |

| `gold_value` | 持有黄金的收益，也用于末层资源排序提示；不恢复单枚宝石评分 UI |

| `reserve_penalty_cap`、`reserve_penalty_base`、`reserve_penalty_eta` | 每张预留的占位代价 = min(上限，基础代价 + 购牌距离 × 距离系数) |

| `winning_threat_bonus`、`winning_threat_surplus` | 当前可购买达标卡的基础威胁收益、超过 15 分的每分收益 |

| `near_win_min_points`、`near_win_base_points`、`near_win_point_value` | 未达 15 分时，达到前者后按 (可达分数 − 基准分) × 系数计算威胁收益 |

| `tactical_min_points` | 非最后一轮开始检查达标购买及最后回应的当前声望下限 |

| `terminal_value`、`terminal_point_value` | 确定胜负的基准值、终局分差权重 |

| `terminal_threshold` | 多样本汇总及取胜识别的终局值界限；须大于零且小于 `terminal_value` |

| `world_value_scale` | 多样本 `tanh` 汇总尺度；与根搜索窗口共用，保持剪枝和评分一致 |

| `no_progress_penalty`、`repetition_penalty` | 完整行动未改变牌面/资源的代价、重返近期公开局面的每次代价 |

| `path_cycle_penalty` | 诊断束搜索中当前路径循环的代价；全宽搜索不做路径循环截断 |

| `recent_history_window`、`recent_position_limit` | 服务从多少条历史记录中读取、最多保留多少个公开行动局面；直接调用时也可显式传 `recent_positions` |

| `tie_action_order` | 同分时行动类型的优先顺序，第一项最高；同类预留仍比较真实目标潜力 |

| `ordering_token_offset` | 末层拿取提示中，已有同色持币数量的分母偏移 |

| `ordering_winning_buy`、`ordering_block_reserve`、`ordering_buy`、`ordering_take`、`ordering_reserve`、`ordering_other` | 末层行动提示的类型优先级，较大者优先；全宽下只影响搜索顺序 |

| `killer_move_count` | 每个剩余深度、行动方记住的剪枝动作数量 |

| `payment_color_candidates` | 诊断束搜索中优先用黄金保留的颜色数量；全宽仍枚举全部合法支付 |

| `defense_min_beam`、`defense_min_width` | 束搜索额外保留拦截行动所需的宽度下限 |

| `defense_max_eta` | 将对手可达标目标识别为应拦截威胁的购牌距离上限 |

| `defense_wide_width`、`defense_wide_slots`、`defense_narrow_slots` | 束搜索宽度达到阈值时、未达阈值时最多保留的额外拦截目标数 |



终局界限用于把确定胜负与普通估值区分开，修改估值量级时应让普通估值仍低于此界限。改变参数属于调整策略，不代表胜率已经提高。



## 一致性与缓存



配置不可变，可用 `params.to_dict()` 导出，`params.fingerprint` 为完整配置的 SHA-256。实战、复盘 `stats.params_id` 与历史实战决策记录包含此标识；并行搜索另给出 `stats.worker_params_ids`。同一配置在进程间往返 JSON 后标识不变。



全部受策略影响的共享估值缓存、颜色需求表和可变购牌距离向量均区分参数；规则汇总、付款与归还枚举等策略无关缓存继续复用。配置哈希预先计算，避免每次缓存查找重新遍历权重。每次搜索自己的置换表和行动缓存不与其他策略共享。



12 组开局、公开/盲抽预留、满手和胜负威胁局面覆盖两个座位及四档搜索；旧实现、省略参数和显式默认参数的全部行动评分、目标潜力及推荐一致。参数测试还覆盖自定义估值的两条距离/估值路径、真实并行进程、逐席实战与复盘、序列化及非法 HTTP 配置。



离线训练可从这份共享配置进化出两席分别使用的参数，详见 [先后手训练框架](ai-training.md)。训练阶段双方固定为相同的两层或三层搜索，通过真实完整对局调整估值参数；选出冠军后，再单独与冻结的原版四层对手评测。导出结果是可直接传入 `ai_params` 的双席列表。

