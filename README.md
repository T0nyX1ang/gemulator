# 宝石模拟器（Gemulator）

双人基础版宝石桌游，支持人人、人机和 AI 自战，以及记录导入、导出和复盘。源码运行需要 Python 3.10+ 和 uv。

## 使用方法

```powershell
uv run --no-dev --extra speedup python main.py
```

程序会自动打开浏览器。服务默认监听 `127.0.0.1:8000`，端口被占用时会选择空闲端口。局域网访问可指定 `--host 0.0.0.0`。加上 `--no-browser` 可单独启动服务。

默认人类先手、AI 后手。新建对局时可切换对战模式。点击“AI 走一步”或“开始自动对局”控制 AI。每个 AI 席位的思考强度都能随时修改，正在进行的计算会按新强度重启。

打开可购卡牌并点击「选择支付宝石」，即可在牌桌上预览默认支付。可调整的颜色每点击一次就少付一枚，达到下限后回到上限，黄金自动补足。「恢复默认」重设支付方案，「撤回动作」取消选牌。在牌桌或再次打开的已选卡牌弹窗里点击「确认购买」即可提交。

拿币时，确认前可点击「撤回动作」重新选择。若拿币后持有超过 10 枚宝石，可点击对弈席的持有宝石或回合栏的宝石选择归还。多枚退币时可重复点击同色增加数量，选满后再点击已选颜色可清除该颜色的选择。确认时一次提交拿取和归还。

预留或盲抽立即生效。若领取黄金后需要退币，可以先查看自己的新预留或市场补牌，再完成归还。AI 也会根据翻牌后的局面选择退币。牌桌记事的预留和退币各占一行，共用一个操作编号。复盘用「下一步」进入同编号的退币界面，查看翻牌后尚未退币的牌桌和对应建议。选择贵族仍计入同一回合。录像继续保留分步记录，也能读取预留中已包含 `return_tokens` 的记录。

点击“复盘”可逐步查看牌桌记事。初始局面标为 `S`，最终结果标为 `F`，位于最后一次行动之后。开启评分后，可查看当前局面的胜率，以及实际操作、购牌、预留、盲抽和换币组合的搜索估值。当前视角已证明一方必胜时，该方胜率显示为 100%。最后一步与 `F` 的评分区都显示实际终局结果。导入记录时若有进行中的对局，须确认覆盖。导入后会自动进入复盘。

记录以增量 JSON 保存开局、玩家设置和每步行动，可在 EXE 和静态版之间互导。新导出的录像使用 `"schema": "gemulator-record-3"`，仍可导入使用整数 `3` 的旧录像。复盘时重新计算行动评分和胜率。文件包含真实牌堆顺序与盲抽卡牌。原生版进度保存在服务内存，静态版进度保存在当前浏览器标签页。

导出的 JSON 可以通过 `scripts/convert_kifu.py` 转换为 Splendor KIFU v1.2 格式。

## 打包

### Windows EXE

```powershell
uv run --extra speedup python -m PyInstaller --noconfirm gemulator.spec
```

双击 `dist/Gemulator.exe` 启动。EXE 内含 NumPy 和 `gemulator.spec` 中 `AI_MODEL` 指定的权重。可用 `--ai-model` 指定其他 Gemulator 检查点。原生版使用 NumPy，可显式指定 `--ai-backend numpy`。

### 静态网页

```powershell
uv run --no-dev python scripts/vendor_runtime.py
uv run --no-dev python build_static.py
uv run --no-dev python serve_static.py
```

发布 `dist/static/` 的内容即可，或使用 `dist/static.zip`。静态版在浏览器工作线程里用 MicroPython 执行规则和搜索，用 JavaScript 展开特征并执行模型推理。每个推理线程首次计算时从 Python 接收一次牌库、贵族和动作特征表，后续只传行动方可见的局面信息和合法动作编号。对手的盲预留只显示等级。可用 `build_static.py --ai-model 路径` 更换打包权重。

打包时自动生成 `simd.wasm`，无需额外安装编译器。静态版默认使用 WebAssembly SIMD 混合精度推理。批量矩阵投影使用四通道 FP32，先完成点积再加偏置，乘加分开计算。单向量投影、层归一化、注意力、GELU、策略头和价值头保留 FP64。Transformer 前馈层的 GELU 使用双通道 FP64 SIMD 在原缓冲区内计算，通过多项式近似指数函数。实体编码器和价值头的 GELU 仍使用 `Math.tanh`。

浏览器不支持 SIMD 或内核加载失败时，自动回退到 JavaScript FP64。两条路径都支持每批最多 8 个局面，浮点舍入和近似计算的差异可能影响评分非常接近的候选动作。运行 MicroPython 仍需浏览器支持基础 WebAssembly。

## AI 对战与复盘

### MCTS

两种版本默认打包 `config/entity-v3.bin.gz`，使用 gzip 压缩的小端 FP32 二进制权重。先手和后手共享权重，模型以当前行动方编码局面。MCTS 综合策略先验、访问次数与局面估值，搜索支付组合、选贵族、换币和预留翻牌后的归还选择。

已有的 `checkpoint.json.gz` 可用以下命令转换成发布权重。输出路径以 `.bin` 结尾时生成未压缩的 FP32 文件。新训练可以用 `--checkpoint-format bin.gz` 直接输出 gzip 压缩的 FP32 权重。

```powershell
uv run --no-dev python scripts/pack_model.py "JSON_CHECKPOINT_PATH" "BINARY_CHECKPOINT_PATH"
```

| 思考强度 | 参数值 | 每次搜索的模拟预算 |
| --- | --- | ---: |
| 快速思考 | `fast` | 400 |
| 标准思考 | `standard` | 800 |
| 深度思考 | `strong` | 1600 |
| 极限思考 | `extreme` | 3200 |

落子与复盘共用这四档 MCTS 预算。对战默认使用深度思考，复盘默认使用极限思考。复盘的前 7/8 预算按正常策略搜索，最后 1/8 仅为当时可见且参与搜索的实战动作补足访问次数。四档访问下限分别为 50、100、200、400 次，跨隐藏局面样本合计，包含已排队等待回传的访问。达到下限后立即恢复正常搜索。补访计入原有预算，不额外启动搜索。

满手预留并退币时，复盘分两次独立搜索，每次使用所选档位的完整预算。极限思考先用 3,200 次模拟选择预留目标，再从实战翻牌后可见的局面重新搜索 3,200 次选择退币。两次各自给实战选择保留至少 400 次访问。退币不复用第一次搜索的访问次数或 Q 值，不改变翻牌前的目标排序和当前胜率。原有必胜验证规则保持不变。

复盘分别列出预留前和实战翻牌后两次决策的评分、胜率、访问次数与建议。市场卡面和盲抽牌堆展示预留前的评分。即使 AI 首选另一个目标，退币建议仍对应实战预留后的局面。对手视角看不到盲抽牌时，仍按可见信息估计。需要随翻牌改变退法才能保胜时，预留可单独证明必胜。退币评分仍以该退法通过的证明为准。

本地 AI 在落子、复盘、竞技场和自对弈中使用两项防循环措施。

- 双方连续各拿币并原样归还一次，且均未获得贵族时，下一手排除原样归还。换币会清零这个连续计数。
- 连续满手换币期间，行动方相同且双方六色持币分别相同，就算同一局面。允许第二次出现，排除会让该局面第三次出现的拿币及归还组合。持币总数增加、购牌、预留或获得贵族后重新计数。

触发过滤时，AI 用原有模拟预算在剩余动作中重新搜索，选择访问次数最多的动作。必胜首着优先，只有重复走法可选时仍允许继续走。玩家的合法操作不受限制，重复局面不会自动判和。录像导入时按实际行动重建计数，复盘中被过滤的实战动作显示 0 次访问，不计分。

### 324 维实体模型

实体模型按行动方视角编码，两个玩家块依次存放行动方和对手。所有颜色字段按白、蓝、绿、红、黑排列，有黄金的字段将黄金放在最后。

| 局面下标 | 内容与归一化 |
| --- | --- |
| `0–5` | 银行六色库存，各除以 7 |
| `6–77` | 双方各 36 维。六色持币数和五色已购卡牌张数各除以 10，总声望除以 15，随后是三个预留槽 |
| `78–173` | 12 个市场槽。市场和预留槽统一为 `[声望/5, 五色卡面费用/7, 卡牌颜色编号/5, 等级/3]`。对手盲预留只写等级，空槽全零 |
| `174–176` | 三级实体牌堆剩余张数，各除以 40 |
| `177–194` | 三个贵族槽，每槽为 `[声望/3, 各色所需卡牌张数/4]` |
| `195–320` | 一级、二级、三级未知牌池各 42 维。候选池包括实体牌堆和对手同级盲预留 |
| `321–323` | 实际席位（先手 0、后手 1）、待退币、待选贵族 |

每级未知池使用同一份行动方可见的候选集合。双方各自的可购概率、缺口和效率用各自资源计算。

| 组内下标 | 内容 |
| --- | --- |
| `0` | 对手该级盲预留张数除以 3 |
| `1–5`、`6–11` | 五色卡牌比例与 0 到 5 点的声望分布 |
| `12–15`、`27–30` | 行动方与对手，未知池中缺 0、至多 1、2、3 枚币的累计比例 |
| `16–19`、`31–34` | 双方按相同阈值计算，最多无放回翻三张时至少命中一张的概率。翻牌数受实际牌堆剩余数限制 |
| `20–25`、`35–40` | 双方各自的五色平均缺口和总缺口，均除以 15。五色缺口先扣除同色已购卡牌张数和持币数，总缺口再扣黄金 |
| `26`、`41` | 双方各自的平均声望效率。逐牌用声望除以至少为 1 的折扣后费用，单牌上限 5，取平均后除以 5 |

网络由 **5 个颜色实体（50 → 96）、18 个发展卡实体（8 → 96）、3 个贵族实体（6 → 96）、3 个牌堆实体（29 → 96）和 1 个全局实体（11 → 96）**组成。牌堆实体用可推导的池大小、盲预留数、实体牌堆数、声望分布和双方各 10 项可购统计构成。全局实体保留双方声望与黄金、三级剩余张数、银行黄金、实际席位和决策阶段。卡牌按费用和卡牌颜色聚合颜色向量，贵族按需求聚合颜色向量。

30 个实体经过 3 层自注意力，每层 4 头，头宽 24，前馈网络宽度 288。全局实体直接经 `96 → 3` 给出动作类型分，经 `96 → 516` 给出目标基础分。注意力输出再经共享的 `96 → 32` 投影生成动作特征。购牌和明订读取对应卡牌，盲订读取对应牌堆，拿币按净变化聚合颜色实体。变体评分还读取支付或归还的资源变化，以及所选贵族的实体。每层只在当前合法选项中归一化。价值头为 `96 → 96 → 48 → 2`，依次给出行动方和对手的价值，MCTS 使用两值相减除以 2 的零和估值。

MCTS 固定根观察者，以可见局面建立根节点，后继按行动和观察者能看到的翻牌结果区分。公开补牌和根观察者自己的盲预留按翻出的卡牌分支，对手的盲预留按等级共享后继。同一个可见结果可以汇集多个采样世界的访问次数。模拟种子、未翻开的牌堆顺序及对根观察者隐藏的卡牌身份都不进入树的标识。

各采样世界使用各自的盘面推进规则，按当前行动方的视角推理并从该世界的合法动作中选招。实际局面更新后从新的可见局面开始搜索。检查点使用 `gemulator-entity-3` 格式。示教样本保存贵族动作到实体槽位的映射。

静态版和原生版在普通非根节点先生成完整的合法动作编号，搜索选中分支后再构造购买、支付、预留及附带的贵族选择等动作字典。根节点、退币阶段、选贵族阶段和行动前已有多位贵族可选的局面保留完整动作。候选顺序与搜索预算不变。

MCTS 通过注入的模型获得合法动作的先验概率和双方估值。模型提供批量接口时，搜索默认收集最多 8 个叶节点，再按原顺序回传结果。原生版由 NumPy 后端执行批量推理，静态版通过浏览器后端执行推理。用 `arena --leaf-batch-size 1` 可以对照逐个推理。继续旧训练或擂台任务时沿用日志里的批大小，旧日志默认为逐个推理。

### 网络拟合与对战

本地全网训练和推理使用 `--extra speedup` 的 NumPy。训练样本是 gzip 压缩的 JSONL，每行为 `[split, state, noble_slots, actions, policy, value]`。其中 `split` 为 `train` 或 `validation`，`state` 为行动方视角的 324 维编码，`noble_slots` 为三个贵族实体索引（空槽为 `-1`）。`actions` 使用 Gemulator 的完整行动编号，`policy` 与其逐项对齐并归一化，`value` 是行动方视角的 `[-1, 1]` 估值。两个数据集按整局拆分，可用多个 `--examples` 合并不同来源的样本。

拟合按验证集的策略 KL 散度与价值均方误差之和选择最佳权重。默认输出 `checkpoint.json.gz`，指定 `--checkpoint-format bin.gz` 时输出 `checkpoint.bin.gz`。续跑沿用原训练的格式。擂台可以通过 `--checkpoint` 显式指定任一格式，也可以从训练目录自动查找权重。`--threads` 默认为检测到的可用逻辑核心数的 75%，向下取整且至少为 1。`fit` 用它控制批内 NumPy 线程数，同一批梯度合并后执行一次 AdamW。`collect` 和 `arena` 用它控制进程数，Windows 上的默认值最多为 61。擂台用相同开局交换先后手，可用 `--resume` 接续。

中断后可在原命令末尾加 `--resume`，并保留原目录、输入和训练设置。采集从最近一次写入进度的批次边界继续，通常每约 25 局保存一次。拟合从最近完成的轮次恢复模型、AdamW、学习率和样本顺序，正在进行的轮次会重跑。擂台跳过已写入结果的对局。

擂台结束时，终端事件 `arena_finished` 的 `opponent` 表示对手类型，`student_results` 统计本地受测模型的胜负平。

`collect`、`fit`、`arena` 和 `evolve` 新建任务时默认从系统随机源取种子。可用 `--seed` 指定整数种子，传入 `--seed null` 与省略参数等效。使用 `--resume` 时，省略 `--seed` 或传入 `--seed null` 都会复用保存的种子。继续拟合时应沿用原来的 `--epochs`，因为总轮数会影响学习率计划。

### 外部模型示教

`collect` 和 `arena` 可通过 `--adapter` 使用外部策略。适配器是包含 `create_adapter(*args)` 的 Python 文件，参数通过可重复的 `--adapter-arg` 传入。适配器实现 `analyze_batch(positions, *, simulations, prior_weight)`，接收一批 `(行动方视角, 合法动作, 搜索种子)`，按顺序返回 `(动作概率, 行动方估值, 已映射动作数)`，也可用 `--deps` 指定已有依赖目录。它沿用等价换币的概率合并，以及购牌与选贵族的条件概率组合。

```powershell
uv run --no-dev --extra speedup python -m scripts.train_network collect `
    --run "TRAINING_PATH" --adapter "ADAPTER_PATH" --adapter-arg "ADAPTER_MODEL_DATA" `
    --deps "INNER_DEPENDENCIES" --games 512 --validation-games 48 --simulations 8 --threads 8
uv run --no-dev --extra speedup python -m scripts.train_network fit `
    --run "TRAINING_PATH" --initial "INITIAL_DATA" --epochs 6 --batch-size 64 --threads 8 --checkpoint-format bin.gz
uv run --no-dev --extra speedup python -m scripts.train_network arena `
    --run "TRAINING_PATH" --adapter "ADAPTER_PATH" --adapter-arg "ADAPTER_MODEL_DATA" `
    --deps "INNER_DEPENDENCIES" --pairs 10 --simulations 128 --seed "SEED" --threads 8
```

**按阶段示教。** `collect --stages all` 是默认行为，采集全局并写入 `examples.jsonl.gz`。指定 `--stages early mid late` 或其中任意几个阶段时，每个选中的阶段分别写入 `examples-early.jsonl.gz`、`examples-mid.jsonl.gz` 或 `examples-late.jsonl.gz`。每个文件继续按整局分配训练和验证样本，`collection.json` 记录各文件的样本数。拟合时用 `--examples` 指定要读取的文件。

任一方达到 7 声望或进入最后一轮时归为 `late`。其余局面从第 16 个玩家回合起归为 `mid`，更早的局面归为 `early`。可用 `--midgame-turn` 和 `--late-game-score` 调整。直接从 `early` 进入 `late` 的对局会跳过 `mid`。搭配 `--deep-simulations 400 --deep-positions 16` 时，先以 `--simulations` 指定的预算生成对局，再从每局按阶段和行动席位合计抽取至多 16 个局面，用 400 次模拟重新标注。切换旧版合并的阶段采集任务时，使用新的 `--run` 目录来生成分阶段文件。

### MCTS 自进化训练

每轮由当前冠军自对弈，保存完整预算搜索的访问分布和价值。拟合时用 `--q-weight` 混合搜索估值与终局结果，更新注意力主干、策略头和价值头。候选和冠军在相同开局交换先后手。默认打 30 局，候选在有胜负的对局中胜率达到 60% 才晋级。

```powershell
uv run --no-dev --extra speedup python -m scripts.train_network evolve `
    --run "TRAINING_PATH" --iterations 10 --jobs 8 --checkpoint-format bin.gz
uv run --no-dev --extra speedup python -m scripts.train_network evolve `
    --run "TRAINING_PATH" --resume --iterations 20 --jobs 8
```

新训练默认从内置权重开始，`--initial` 可以指定其他 `gemulator-entity-3` 检查点。省略 `--seed` 时用系统随机源生成种子。每轮的 `examples.jsonl.gz` 可供 `fit --examples` 直接读取。

默认每轮采集 300 局训练和 8 局验证，保留最近三轮样本用于拟合，可用 `--games`、`--validation-games` 和 `--history-iterations` 调节。自对弈按完整对局分配进程，`--threads` 控制拟合线程，默认值与 `fit` 一致。到达 `--max-turns` 的棋局按当前声望及购牌数判定，统计中的 `turn_caps` 记录这类棋局。默认连续三轮未晋级时停止，可在续训时指定 `--stop-after-failures 0` 关闭这项限制。

`--iterations` 是累计轮数。续训沿用保存的训练与搜索配置，复用已完成的采样和拟合结果，并从已记录的擂台对局接续。每轮先后手结果记录在 `run.json`。初始模型、候选和当前冠军均使用 `--checkpoint-format` 指定的格式，默认使用 `json.gz`。

### 必胜检查

AI 从当前行动方视角先做一步必胜检查。先手触发终局后，求解器仍会检查后手最后一回合能否追平或反超。同分时按已购发展卡数量判定。声望达到 7 或进入最后一轮时，按所选档位验证接下来的完整回合。`gemulator/ai/checkmate/analysis.py` 中的 `LIMITS` 依次设置搜索手数和限时秒数。归还宝石和选择贵族计入同一个回合。

必胜求解器逐一验证各个首着。某张合法补牌能反证当前首着时，可以结束这一个首着的检查，继续验证其余首着。抽牌结果可见后，可以对每种结果选择不同的归还方式。行动方直接使用自己知道的预留牌，对手的盲预留保留在同级未见牌池中。搜索按一手、两手、三手递进，在最短必胜手数完成首着检查后结束。找到唯一必胜首着时直接执行，有多个时按 MCTS 评分选择。未找到必胜首着时，由 MCTS 选择行动。

网页对战的 AI 始终开启激进验证。直接调用 `POST /api/ai-step` 时默认开启，可传入 `ignore_defender_blind: false` 关闭。开启后，验证略过防守方购买盲预留牌的应手，仍保留预留占槽和未知补牌分支。依赖此假设的结果显示为「乐观胜势」。复盘始终按完整信息约束重新验证。

展开「最近一手的思路」可查看 AI 执行的动作和至多三条盘面变化（`last_ai` 中的 `effects`）。说明涵盖可购牌、防守、贵族竞争、库存和双取、黄金替代、卡牌折扣及必胜检查的结论。「退币取舍」比较实际归还与改还一枚其他颜色的币对购买明牌的影响，预留后退币可考虑已经翻开的市场补牌。「恢复预留」仅在买下预留牌使预留从 3 张降到 2 张时显示。明牌只包括市场和公开预留，计算可得声望时最多计入一位贵族。对手能否一次拿齐缺币会考虑黄金、合法拿币组合与持币上限。

这些说明只描述公开局面和已完成的搜索，不展示盲预留牌的身份或推演中的假设补牌。标题栏仅显示推演局面数和耗时。

复盘时，「AI 建议」下方最多显示两个备选方案（`alternatives`）。普通局面只显示已访问且评分比 AI 建议低不超过 2.0 分的方案。已证明必胜时，只显示其他已证明必胜的首着。已证明必败或 AI 建议评分为 −100.0 分时，保留 AI 建议，隐藏全部备选。预留与翻牌后的退币分别排名和筛选，退币备选见 `return_decision.alternatives`。这些信息不写入录像。

四档思考强度的三手验证均为每次最多 10 秒，超时的验证显示「未判定」。已证实的走法仍可用于实战选招。从两手开始，原生 Python 和 EXE 使用多进程，静态版使用 Web Workers 并行验证首着。静态版分段运行同一次搜索，让解释器在段与段之间回收临时内存。搜索工作器上限为环境报告的逻辑核心数的 75%，向下取整。例如 16 核最多使用 12 个工作器。可用工作器少于 2 个时串行验证。原生版可通过 `GEMULATOR_CHECKMATE_JOBS` 调低工作进程数，Windows 还受 Python 进程池的 61 进程限制。

### 胜率分析

当前胜率使用 MCTS 的根节点回传均值 `root_value`。动作胜率使用该首着已完成访问的平均回传值 `q`，各隐藏局面按访问次数加权。两种值都以当前行动方为正方向，按 `(1 + 值) / 2` 换算，平局在估值中按双方各得半分处理。动作评分按 `100 × q` 显示。零访问的动作保留合法选项和访问次数，`q` 为空，未证明胜负时评分与胜率也为空。推荐行动按访问次数排序，同访次按 Q 排序，必胜首着优先。

当前胜率与翻牌前的行动评分来自同一次搜索。以行动方视角复盘时，使用行动方已知的信息，包括自己的盲预留牌。以另一席视角复盘时，两项结果均按双方公开信息估计。切换视角后，胜率可能因可见信息不同而变化。实战翻牌后的退币评分仍使用翻牌后可见的信息。必胜检查使用行动方视角并验证应手及未知抽牌。已证明的首着显示评分 `+100.0` 和胜率 100%，并标记 `forced_win` 和 `checkmate_depth`。必胜实例路线默认折叠。

实战走出严格证明的必胜首着后，下一步复盘显示胜方 100%、应手方 0%。应手方所有可见应手标记 `forced_loss`，评分为 `-100.0`、胜率为 0%，仍按 MCTS 的原始访问次数和 `q` 推荐行动。直接跳转时会按上一手行动方当时可见的信息单独核验实战首着。满手预留还会核验翻牌后的实际退币。未走出必胜招、未能证实或只有实战乐观验证时，不沿用必胜结论。胜方再次行动时重新分析，终局以实际结果为准。

`win_rate.method` 的取值为 `mcts`、`forced` 和 `terminal`。它们分别表示搜索估计、已证明必胜和实际终局。`win_rate.probabilities` 按先手、后手、平局排列。搜索估计将平局折入双方胜率，数组第三项填 0。实际终局为平局时返回 `[0, 0, 1]`。

## 文件简介

| 路径 | 用途 |
| --- | --- |
| `main.py`、`gemulator.spec` | 服务入口与 EXE 打包 |
| `gemulator/engine.py`、`gemulator/catalog.py` | 双人规则基础版卡牌核心引擎 |
| `gemulator/rules.py` | 完整回合的枚举与执行、局面视角 |
| `gemulator/api.py`、`gemulator/storage.py` | 接口、内存对局与复盘 |
| `gemulator/ai/effects.py` | 根据公开盘面与实战验证结果说明招法效果 |
| `gemulator/ai/checkmate/` | 一步终局检查、多回合必胜证明与盘面分析 |
| `gemulator/ai/mcts/`、`config/entity-v3.bin.gz` | MCTS、策略与价值网络、默认权重 |
| `gemulator/ai/backend/numpy/` | NumPy 推理与离线训练后端 |
| `static/`、`build_static.py`、`serve_static.py` | 共享 UI、静态打包与预览 |
| `gemulator/ai/training/`、`scripts/train_network.py` | 教师示教、自进化训练和权重对战 |

## API 参数

原生版使用 HTTP。静态版使用相同路径与数据格式，通过 `Gemulator.request(path, options)` 在浏览器中调用。

| 方法与路径 | 参数 |
| --- | --- |
| `GET /api/state` | 可选 `viewer`（`0` 或 `1`） |
| `GET /api/replay` | `step` 从 `0` 开始，可选 `viewer`、`game_id`、`session_id`。传入 `stage=return` 查看该编号预留后、归还前的局面 |
| `GET /api/replay-analysis` | 接受 `step`、`viewer`、`game_id`、`session_id`、`level`、`request_id`，`mode` 默认为 `actions`。返回 `root_value`、`win_rate`、`actions`、`recommendation`、`alternatives`、`actual_operation` 和 `checkmate.attack`。动作结果包含 `q`、`win_probability` 和 `visits`。预留并退币时，`actual_operation.opening` 给出翻牌前的实战预留评分，`return_decision` 给出翻牌后的实战退法、AI 推荐与备选、当前胜率和可见的新牌。预留目标的模拟退法列在 `actions[].return_options`，实战翻牌后的独立搜索结果列在顶层 `return_options`，模拟次数见 `stats.return_simulations` |
| `POST /api/actions` | `revision`、`player_id`、`action`，以及行动所需的 `tokens`、`card_id`、`level`、`payment`、`noble_id` 或 `return_tokens` |
| `POST /api/new-game` | `revision`，可选 `names`、`controllers`、`seed`、`ai_levels`。`null` 或省略种子时使用系统随机源 |
| `POST /api/ai-step` | `revision`，可选 `automatic`（仅在自动对局启用后落子）和 `ignore_defender_blind`（默认 `true`，传入 `false` 使用严格验证） |
| `POST /api/ai-control` | `revision`，以及 `running` 或按席位排列的 `ai_levels` |
| `POST /api/replay-analysis-cancel` | `step`、`viewer`、`level`、`game_id`、`session_id`，可选 `request_id` |
| `GET /api/record/export` | 返回可导入的增量 JSON |
| `POST /api/record/import` | `revision`、`record` |

修改局面的请求可带 `session_id`，用于拒绝服务重启前的操作。`revision` 使用当前 `/api/state` 返回的版本。

结束后的状态通过 `result_message` 返回结果文案。网页把该文案显示为独立的 `F`，操作数与录像中的行动编号保持一致。
