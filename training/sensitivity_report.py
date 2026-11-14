"""Paired win-rate effects and UTF-8 Markdown/CSV sensitivity reports."""

from collections import Counter, defaultdict
import csv
from io import StringIO
from pathlib import Path
import statistics

from gemulator.ai.params import player_params
from .training_common import atomic_write_bytes, read_json, write_json


def outcome(row, seat):
    if row is None:
        return "pending"
    if row["status"] != "finished":
        return "unfinished"
    return "draw" if len(row["winners"]) == 2 else "win" if row["winners"] == [seat] else "loss"


def paired_interval(deltas, units=1):
    """Empirical paired bootstrap by exact convolution, without random noise."""
    if not deltas:
        return None
    counts, n, distribution = Counter(deltas), len(deltas), {0: 1.0}
    for _ in deltas:
        updated = defaultdict(float)
        for total, probability in distribution.items():
            for delta, count in counts.items():
                updated[total + delta] += probability * count / n
        distribution = updated
    interval = []
    for quantile in (.025, .975):
        cumulative = 0.0
        for total, probability in sorted(distribution.items()):
            cumulative += probability
            if cumulative >= quantile:
                interval.append(total / (n * units))
                break
    return interval


def summarize(ids, baseline_ids, seat, records):
    outcomes = [outcome(records.get(key), seat) for key in ids]
    counts = Counter(outcomes)
    finished = counts["win"] + counts["draw"] + counts["loss"]
    pairs = [(outcome(records.get(key), seat), outcome(records.get(base), seat)) for key, base in zip(ids, baseline_ids)]
    pairs = [(after, before) for after, before in pairs if after not in ("pending", "unfinished") and before not in ("pending", "unfinished")]
    deltas = [int(after == "win") - int(before == "win") for after, before in pairs]
    paired_wins = sum(after == "win" for after, _ in pairs)
    baseline_wins = sum(before == "win" for _, before in pairs)
    return {"requested": len(ids), "finished": finished, "pending": counts["pending"], "unfinished": counts["unfinished"],
            "wins": counts["win"], "draws": counts["draw"], "losses": counts["loss"],
            "win_rate": counts["win"] / finished if finished else None,
            "paired_seeds": len(pairs), "paired_candidate_wins": paired_wins, "baseline_wins": baseline_wins,
            "baseline_win_rate": baseline_wins / len(pairs) if pairs else None,
            "win_rate_delta": sum(deltas) / len(deltas) if deltas else None,
            "improved_seeds": deltas.count(1), "worsened_seeds": deltas.count(-1),
            "paired_delta95": paired_interval(deltas), "complete": len(pairs) == len(ids)}


def collect_records(run, manifest, plan):
    records = {}
    for spec in plan["games"]:
        path = Path(run) / "games" / (spec["id"] + ".json")
        if not path.is_file():
            continue
        row = read_json(path)
        policies = player_params([player["params"] for player in spec["players"]])
        if (row.get("match_id") != spec["id"] or row.get("source_id") != manifest["source_id"]
                or row.get("seed") != spec["seed"] or row.get("policy_ids") != [p.fingerprint for p in policies]
                or row.get("status") not in ("finished", "unfinished")
                or (row["status"] == "finished" and row.get("winners") not in ([0], [1], [0, 1]))
                or (row["status"] == "unfinished" and row.get("winners") != [])):
            raise ValueError(f"Result does not match the frozen experiment: {path.name}")
        records[spec["id"]] = row
    return records


def rank_parameters(cases, seats):
    paths = list(dict.fromkeys(case["parameter"] for case in cases))
    ranking = []
    for path in paths:
        item = {"parameter": path, "seats": {}}
        effects = []
        for seat in seats:
            unique = {}
            for case in cases:
                stats = case["seats"][str(seat)]
                if case["parameter"] == path and stats["complete"] and case["changed"][seat]:
                    unique.setdefault(case["values"][seat], (case, stats))
            values = list(unique.values())
            if not values:
                item["seats"][str(seat)] = {"tested_distinct_values": 0, "max_abs_delta": None}
                continue
            strongest = max(values, key=lambda pair: abs(pair[1]["win_rate_delta"]))
            best = max(values, key=lambda pair: pair[1]["win_rate_delta"])
            worst = min(values, key=lambda pair: pair[1]["win_rate_delta"])
            seat_data = {"tested_distinct_values": len(values),
                         "max_abs_delta": abs(strongest[1]["win_rate_delta"]),
                         "mean_abs_delta": statistics.mean(abs(stats["win_rate_delta"]) for _, stats in values),
                         "best_delta": best[1]["win_rate_delta"], "best_case": best[0]["id"],
                         "worst_delta": worst[1]["win_rate_delta"], "worst_case": worst[0]["id"],
                         "strongest_case": strongest[0]["id"]}
            item["seats"][str(seat)] = seat_data
            effects.extend(abs(stats["win_rate_delta"]) for _, stats in values)
        item["max_abs_delta"] = max(effects) if effects else None
        item["mean_abs_delta"] = statistics.mean(effects) if effects else None
        ranking.append(item)
    return sorted(ranking, key=lambda item: (item["max_abs_delta"] is None, -(item["max_abs_delta"] or 0),
                                            -(item["mean_abs_delta"] or 0), item["parameter"]))


def analyze(manifest, plan, records):
    seats, groups = manifest["config"]["seats"], plan["groups"]
    baseline = {str(seat): summarize(groups["baseline"][str(seat)], groups["baseline"][str(seat)], seat, records) for seat in seats}
    cases = []
    for definition in manifest["cases"]:
        case = {**definition, "seats": {str(seat): summarize(groups[definition["id"]][str(seat)], groups["baseline"][str(seat)], seat, records)
                                         for seat in seats}}
        # Whole-seed differences retain the relationship between swapped seats.
        seed_deltas = []
        for index in range(manifest["config"]["pairs"]):
            deltas = []
            for seat in seats:
                after = outcome(records.get(groups[definition["id"]][str(seat)][index]), seat)
                before = outcome(records.get(groups["baseline"][str(seat)][index]), seat)
                if after in ("pending", "unfinished") or before in ("pending", "unfinished"):
                    break
                deltas.append(int(after == "win") - int(before == "win"))
            if len(deltas) == len(seats):
                seed_deltas.append(sum(deltas))
        case["combined"] = {"paired_seeds": len(seed_deltas),
                            "complete": len(seed_deltas) == manifest["config"]["pairs"],
                            "win_rate_delta": sum(seed_deltas) / (len(seed_deltas) * len(seats)) if seed_deltas else None,
                            "paired_delta95": paired_interval(seed_deltas, len(seats))}
        cases.append(case)
    return {"protocol": manifest["protocol"], "baseline_model_id": manifest["baseline"]["model_id"],
            "source_id": manifest["source_id"], "cost": plan["cost"],
            "completed_games": len(records), "unfinished_games": sum(row["status"] != "finished" for row in records.values()),
            "complete": len(records) == len(plan["games"]), "baseline": baseline, "cases": cases,
            "rankings": rank_parameters(cases, seats)}


def percent(value, signed=False):
    return "待完成" if value is None else f"{value * 100:{'+' if signed else ''}.2f}%"


def number(value):
    return str(value) if type(value) is int else f"{value:.8g}"


def write_report(run, manifest=None, plan=None):
    from .sensitivity import build_plan, load_run

    run = Path(run).resolve()
    if manifest is None:
        manifest, _ = load_run(run)
    plan = build_plan(manifest) if plan is None else plan
    records = collect_records(run, manifest, plan)
    summary = analyze(manifest, plan, records)
    write_json(run / "summary.json", summary)
    write_csv(run / "cases.csv", [
        {"parameter": case["parameter"], "seat": seat, "direction": case["direction"], "magnitude": case["magnitude"],
         "baseline_value": case["baseline_values"][int(seat)], "value": case["values"][int(seat)],
         "changed": case["changed"][int(seat)], "case_id": case["id"], **stats,
         "paired_delta95": str(stats["paired_delta95"])}
        for case in summary["cases"] for seat, stats in case["seats"].items()])
    write_csv(run / "rankings.csv", [
        {"parameter": item["parameter"], "seat": seat, **stats}
        for item in summary["rankings"] for seat, stats in item["seats"].items()])
    seats, by_id = manifest["config"]["seats"], {case["id"]: case for case in summary["cases"]}
    labels = {0: "先手", 1: "后手"}
    baseline_lines = [f"| {labels[int(seat)]} | {stats['finished']} | {stats['wins']} | {stats['draws']} | {stats['losses']} | {percent(stats['win_rate'])} |"
                      for seat, stats in summary["baseline"].items()]
    ranking_lines = []
    for rank, item in enumerate(summary["rankings"], 1):
        cells = []
        for seat in seats:
            stats = item["seats"][str(seat)]
            if stats["max_abs_delta"] is None:
                cells.append("待完成 / 无有效扰动")
            else:
                strongest = by_id[stats["strongest_case"]]
                effect = strongest["seats"][str(seat)]["win_rate_delta"]
                cells.append(f"{percent(stats['max_abs_delta'])}（{number(strongest['values'][seat])}，变化 {percent(effect, True)}）")
        ranking_lines.append(f"| {rank} | `{item['parameter']}` | " + " | ".join(cells)
                             + f" | {percent(item['mean_abs_delta'])} |")
    detail_lines = []
    magnitude_labels = {"small": "小", "medium": "中", "large": "大"}
    for case in summary["cases"]:
        for seat, stats in case["seats"].items():
            actor = int(seat)
            ci = stats["paired_delta95"]
            interval = "待完成" if ci is None else f"{percent(ci[0], True)}—{percent(ci[1], True)}"
            note = "已完成" if stats["complete"] else f"待完成 {stats['pending']} / 未结束 {stats['unfinished']}"
            if not case["changed"][actor]:
                note = "原值已在该方向边界；复用基线"
            detail_lines.append(f"| `{case['parameter']}` | {labels[actor]} | {'+' if case['direction'] > 0 else '-'}{magnitude_labels[case['magnitude']]} | {number(case['baseline_values'][actor])} → {number(case['values'][actor])} | {stats['wins']}/{stats['draws']}/{stats['losses']} | {percent(stats['win_rate'])} | {percent(stats['win_rate_delta'], True)} | {interval} | {note} |")
    state = read_json(run / "checkpoint.json")
    parameter_columns = " | ".join(f"{labels[seat]}最大绝对变化（对应取值）" for seat in seats)
    coverage = sum(item["max_abs_delta"] is not None for item in summary["rankings"])
    text = f"""# best 单参数敏感性实验

## 进度与固定条件

- 基准模型：`{manifest['baseline']['model_id']}`，快照为 [baseline-params.json](baseline-params.json)。对手始终使用这一份原始基准。
- 搜索深度：{manifest['config']['depth']} 层，全量搜索，无每步时间、节点或分支上限；保留已有的等价剪枝和确定获胜提前完成路径。
- 每个参数测试正、负两个方向，每方向小、中、大三档。每个变体、每个被测座位各 {manifest['config']['pairs']} 局；座位为 {', '.join(labels[seat] for seat in seats)}。
- 小档和中档分别向该方向边界移动剩余距离的 {manifest['config']['small']:.0%}、{manifest['config']['medium']:.0%}；大档精确取对应上下界。
- 整数参数保持整数，至少移动 1；取整后重复的值只实际对战一次，结果回填对应档位。已在边界的方向复用基线，且不计入敏感度排名。
- {plan['cost']['parameters']} 个参数、{plan['cost']['variants']} 个变体，共 {plan['cost']['candidate_comparisons']:,} 条候选比较记录；合并重复阵容后实际需要 {plan['cost']['unique_games']:,} 局（包含基线）。
- 当前已完成 {summary['completed_games']:,}/{plan['cost']['unique_games']:,} 局尝试，其中 {summary['unfinished_games']} 局达到步数上限仍未结束。运行状态为 `{state['status']}`，累计对战耗时 {state['wall_seconds'] / 60:.2f} 分钟。

## 原 best 自我对战基线

全部变体共用同一批系统随机或显式指定的开局种子。先运行原 best 对原 best，记录对应席位本来能赢多少局。参数影响按“变体胜率减去同种子、同席位的基线胜率”计算，避免将游戏的先手优势当作参数收益。

| 席位 | 完成局数 | 胜 | 平 | 负 | 原 best 胜率 |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(baseline_lines)}

## 哪些参数影响较大

已覆盖 {coverage}/{len(summary['rankings'])} 个参数。按两席所有有效扰动的最大绝对胜率变化降序排列，同值时参考平均绝对变化。表中的数值是胜率差；例如变化 +6.25% 表示提高 6.25 个百分点。

| 排名 | 参数 | {parameter_columns} | 平均绝对变化 |
| --- | --- | {' | '.join('---' for _ in seats)} | --- |
{chr(10).join(ranking_lines)}

平均值只统计已完成、确实改变了参数的不同取值。整数取整后的重复档位不会被重复加权。排名依据已完成的单席实验，未完成或有未结束局的单席实验不进入排名；因此中途报告的排名可能变化。

## 每个方向和幅度的成绩

“胜/平/负”来自被测参数视角。胜率只将胜局计作胜利，平局不折算为半胜；平局或负局在配对获胜指示中均为 0。未结束局不算平局，也不参加影响排名。

| 参数 | 席位 | 方向/幅度 | 参数变化 | 胜/平/负 | 胜率 | 相对基线变化 | 变化的配对 95% 区间 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(detail_lines)}

## 如何使用统计结果

区间按同种子“变体是否获胜减去基线是否获胜”整组 bootstrap，并用经验分布的精确卷积计算。`summary.json` 另外保存先后手合计的配对变化，合计时保留同种子交换座位的相关性。

这是多参数探索性筛选；每席 {manifest['config']['pairs']} 局仍存在抽样波动，最大值排序也会放大偶然极值。区间未经多重比较校正，适合寻找值得继续验证的参数。正向收益需要用新种子确认；单参数结果不能直接推断多个参数同时改变后的效果，也不能代表面对全部对手的综合胜率。

## 文件与恢复

- [summary.json](summary.json)：完整分席结果、合计影响与排名；[cases.csv](cases.csv)：各参数、方向、幅度的逐项统计；[rankings.csv](rankings.csv)：分席敏感度排名。
- [manifest.json](manifest.json) 固定源码、基准参数、上下界、全部变体和开局种子；[plan.json](plan.json) 给出实际对局数量。
- 每局结果及可恢复局面保存于 `games/`。恢复使用 `run --resume`，不会重新抽种子或改用当前磁盘上的 best。

报告仅为 Markdown，Markdown、CSV 和 JSON 均使用无 BOM 的 UTF-8。
"""
    atomic_write_bytes(run / "report.md", text.encode("utf-8"))
    return summary


def write_csv(path, rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_bytes(path, stream.getvalue().encode("utf-8"))
