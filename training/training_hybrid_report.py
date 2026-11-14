"""Readable UTF-8 Markdown diagnostics for fixed-position training behavior."""

from pathlib import Path

from gemulator.catalog import CARDS, TOKEN_COLORS
from .training_common import atomic_write_bytes


_COLORS = {"white": "白色", "blue": "蓝色", "green": "绿色", "red": "红色", "black": "黑色", "gold": "金币"}
_KINDS = {"take": "拿取宝石", "buy": "购买卡牌", "reserve": "预留卡牌", "pass": "跳过",
          "return_tokens": "归还宝石", "choose_noble": "领取贵族"}
_TAGS = {"opening": "开局", "midgame": "中盘", "endgame": "残局", "full_hand": "满手压力"}


def _text(value):
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _short(value):
    return "`" + _text(value)[:8].replace("`", "") + "`"


def _ids(values):
    return "、".join(_short(value) for value in values) or "无"


def _tokens(values, *, signed=False):
    return "、".join(f"{_COLORS.get(color, color)} {amount:+d}" if signed
                    else f"{_COLORS.get(color, color)}×{amount}"
                    for color in TOKEN_COLORS if (amount := values.get(color, 0))) or "无"


def _rate(value):
    return "不适用" if value is None else f"{value:.2%}"


def _target(action, features):
    target = features.get("target") or CARDS.get(action.get("card_id"), {})
    if target.get("blind") or (action.get("action") == "reserve" and "card_id" not in action):
        return f"盲抽 {target.get('level', action.get('level', '?'))} 级牌；颜色、分数和费用未知"
    if target:
        return (f"{_text(target.get('id', action.get('card_id', '未知卡')))}；{target.get('level', '?')} 级；"
                f"永久加成：{_COLORS.get(target.get('bonus'), '未知')}；{target.get('points', '?')} 分；"
                f"原始费用：{_tokens(target.get('cost', {}))}")
    return "无"


def _action_text(action, features=None):
    """Keep a complete action's collection, payment and return distinguishable."""
    if action is None:
        return "轨迹已结束"
    features = features or {}
    kind = action.get("action", "unknown")
    returned = dict(action.get("return_tokens", {}))
    followups = action.get("followups", [])
    for command in followups:
        if command.get("action") == "return_tokens":
            for color, amount in command.get("tokens", {}).items():
                returned[color] = returned.get(color, 0) + amount
    taken = dict(action.get("tokens", {})) if kind == "take" else {}
    payment = dict(action.get("payment", {})) if kind == "buy" else {}
    net = features.get("net_tokens")
    if kind == "reserve" and net is not None:
        received_gold = net.get("gold", 0) + returned.get("gold", 0)
        if received_gold:
            taken["gold"] = received_gold
    if net is None and kind in ("take", "buy", "return_tokens"):
        net = {color: taken.get(color, 0) - payment.get(color, 0) - returned.get(color, 0)
               for color in TOKEN_COLORS}
        if kind == "return_tokens":
            net = {color: -amount for color, amount in action.get("tokens", {}).items()}
            returned = dict(action.get("tokens", {}))
    details = [_KINDS.get(kind, _text(kind))]
    if "card_id" in action or kind == "reserve":
        details.append("目标：" + _target(action, features))
    if kind in ("take", "buy", "reserve", "return_tokens"):
        collection = _tokens(taken) if kind != "reserve" or features else "原记录未提供金币净变化"
        details.extend(("拿取：" + collection, "归还：" + _tokens(returned), "支付：" + _tokens(payment),
                        "净变化：" + (_tokens(net, signed=True) if net is not None else "原记录未提供")))
    if kind == "choose_noble":
        details.append("贵族：" + _text(action.get("noble_id", "未知")))
    extras = []
    for command in followups:
        if command.get("action") == "return_tokens":
            continue
        label = _KINDS.get(command.get("action"), command.get("action", "未知"))
        if "noble_id" in command:
            label += " " + _text(command["noble_id"])
        extras.append(label)
    if extras:
        details.append("后续选择：" + "、".join(extras))
    return "；".join(details)


def _fixed_seat(lines, report):
    seat = report["seat"]
    lines.extend((f"## {'先手' if seat == 0 else '后手'}固定局面", "",
                  f"候选 {report.get('candidate_count', 0)} 个；独立参数 {report.get('distinct_policies', 0)} 套；"
                  f"固定局面 {report.get('probe_count', 0)} 个；动作签名 {report.get('distinct_signatures', 0)} 种。", ""))
    probes = report.get("probes", [])
    if not probes:
        lines.extend(("没有可用的固定局面，不能据此判断候选行为是否相同。", ""))
        return
    comparisons = report.get("comparisons", [])
    total = len(comparisons) * report.get("probe_count", len(probes))
    lines.extend(("以下汇总以“候选对 × 同一固定局面”为单位；同一组比较可以同时满足多个条件。", "",
                  "| 比较条件 | 次数 | 占全部比较比例 |", "| --- | ---: | ---: |"))
    for field, label in (("same_action", "完整动作相同（包含支付、归还及后续选择）"),
                         ("same_intent", "主要意图相同（忽略支付、归还及后续选择）"),
                         ("same_kind", "操作种类相同"), ("same_net_tokens", "各颜色净变化相同"),
                         ("same_target_color", "双方已知目标卡的加成颜色相同")):
        count = sum(row.get(field, 0) for row in comparisons)
        lines.append(f"| {label} | {count}/{total} | {_rate(count / total if total else None)} |")
    lines.append("")
    shared = [group for group in report.get("signature_groups", []) if len(group["candidates"]) > 1]
    if shared:
        lines.extend(("在本组全部固定局面中选择相同完整动作的候选：", ""))
        for group in shared:
            lines.append("- " + _ids(group["candidates"]))
        lines.append("")
    for index, probe in enumerate(probes, 1):
        tags = "、".join(_TAGS.get(tag, _text(tag)) for tag in probe.get("tags", [])) or "未标注阶段"
        lines.extend((f"### 局面 {index}：第 {probe.get('turn', '?')} 回合，{tags}", "",
                      f"局面 {_short(probe['id'])}；不同完整动作 {probe.get('distinct_actions', len(probe.get('action_groups', [])))} 种。", "",
                      "| 完整动作及资源变化 | 候选 |", "| --- | --- |"))
        for group in probe.get("action_groups", []):
            lines.append(f"| {_action_text(group['action'], group.get('features', {}))} | {_ids(group['candidates'])} |")
        lines.append("")


def _trajectory_section(lines, report):
    lines.extend(("## 真实对局轨迹", "",
                  f"实际对局 {report.get('unique_actual_matches', 0)} 局，其中可重放 {report.get('available_matches', 0)} 局。"
                  f"同种子、同对手、同席位的候选轨迹对共 {report.get('compared_pairs', 0)} 对，"
                  f"完整轨迹相同 {report.get('same_trajectory_pairs', 0)} 对"
                  f"（{_rate(report.get('same_trajectory_rate'))}）。", "",
                  "首次分歧之前，两条轨迹共享相同操作历史。分歧之后的局面可能不同，因此不能把后续相同回合的动作直接视为策略优劣比较。", ""))
    unavailable = sum(len(context.get("unavailable_candidates", [])) for context in report.get("contexts", []))
    if unavailable:
        lines.extend((f"有 {unavailable} 条候选轨迹缺少可重放日志，未纳入轨迹比较。", ""))
    examples = []
    for context in report.get("contexts", []):
        for comparison in context.get("comparisons", []):
            if comparison.get("first_difference") is not None:
                examples.append((context, comparison))
    if not examples:
        lines.extend(("没有可展示的首次分歧记录。缺少轨迹时，这不代表候选行为相同。", ""))
        return
    lines.extend(("首次分歧示例（最多 6 个）：", ""))
    for index, (context, comparison) in enumerate(examples[:6], 1):
        difference = comparison["first_difference"]
        lines.extend((f"### 分歧示例 {index}", "",
                      f"{'先手' if context.get('seat') == 0 else '后手'}；种子 `{context.get('seed')}`；"
                      f"对手 {_short(context.get('opponent_id', '未知'))}；候选 {_ids(comparison['candidates'])}。"
                      f"共同历史 {comparison.get('shared_prefix_turns', 0)} 步，第 {difference['turn']} 步首次不同。", ""))
        for label, key in (("候选一", "first"), ("候选二", "second")):
            row = difference.get(key)
            actor = "" if row is None else f"{'先手' if row.get('actor') == 0 else '后手'}操作："
            lines.append(f"- {label}：{actor}{_action_text(None if row is None else row.get('action'))}")
        lines.append("")


def _spsa_section(lines, data):
    if data is None:
        return
    seats = data.get("seats", []) if isinstance(data, dict) else data
    lines.extend(("## SPSA 配对试验", "",
                  "正负扰动使用同种子、同对手、同席位的对局；严格胜率把平局和负局都计为未胜。梯度只产生候选，最终冠军仍须通过独立确认。", ""))
    for seat, entries in enumerate(seats):
        label = "先手" if seat == 0 else "后手"
        if not entries:
            lines.extend((f"{label}：本轮未进行 SPSA 配对，使用随机单席候选。", ""))
        for entry in entries:
            result = entry.get("result", {})
            lines.extend((f"### {label}扰动 {_short(entry.get('pair_id', result.get('pair_id', '未知')))}", "",
                          f"匹配种子对 {result.get('pairs', 0)} 个，双方均完成 {result.get('finished_pairs', 0)} 个；"
                          f"结果{'有效' if result.get('eligible') else '无效，未更新梯度状态'}。", "",
                          f"正扰动胜率 {_rate(result.get('plus_win_rate'))}；负扰动胜率 {_rate(result.get('minus_win_rate'))}；"
                          f"差值 {_rate(result.get('difference'))}。", "",
                          "| 梯度候选 | 实际学习率 | 是否纳入候选池 |", "| --- | ---: | --- |"))
            for proposal in entry.get("proposals", []):
                rate = proposal.get("learning_rate")
                lines.append(f"| {_short(proposal.get('id', '未知'))} | {rate:.6g} | {'是' if proposal.get('admitted') else '否（未改变参数或与已有候选重复）'} |"
                             if rate is not None else f"| {_short(proposal.get('id', '未知'))} | 未提供 | {'是' if proposal.get('admitted') else '否'} |")
            lines.append("")


def write_behavior_markdown(path, behavior_report_data, spsa_data=None):
    """Atomically write a readable Chinese report as UTF-8 without a BOM."""
    generation = behavior_report_data.get("generation", "未知")
    lines = [f"# 第 {generation} 轮训练行为分析", "",
             "本报告比较同一合法玩家视角下的完整操作、主要意图及资源变化，不跨参数比较搜索估值。"
             "参数不同但在样本局面中动作相同，仅说明样本行为相通，不能证明全局策略等价，也不允许复用另一套参数的搜索分数。", ""]
    reports = behavior_report_data.get("fixed_positions", [])
    if not reports:
        lines.extend(("本轮没有固定局面诊断数据。", ""))
    for report in reports:
        _fixed_seat(lines, report)
    _trajectory_section(lines, behavior_report_data.get("trajectories") or {})
    _spsa_section(lines, spsa_data)
    path = Path(path)
    atomic_write_bytes(path, ("\n".join(lines).rstrip() + "\n").encode("utf-8"))
    return path
