"""Convert a Gemulator replay to the BGA-style Splendor KIFU v1.2 format."""

import argparse
import hashlib
import json
import re
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemulator.api import _saved_board, record_components, validate_action
from gemulator.catalog import CARDS, TOKEN_COLORS
from gemulator.engine import apply_action, bonuses, default_payment, score

_GEMS = tuple(zip(TOKEN_COLORS, "WUGRKD", strict=True))
_TIERS = ("1", "2", "3")
_EXPORT_DATE = re.compile(r"gemulator-record-(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-\d{3}Z)")


def _counts(tokens, *, include_gold=True):
    colors = _GEMS if include_gold else _GEMS[:-1]
    return "".join(f"{symbol}{tokens.get(color, 0)}" for color, symbol in colors)


def _letters(tokens):
    return "".join(symbol * tokens.get(color, 0) for color, symbol in _GEMS)


def _number(identifier):
    return int(identifier[1:])


def _ids(items):
    return ",".join(str(_number(item)) for item in items)


def _position(game):
    rows = []
    for tier in _TIERS:
        slots = [str(_number(cid)) for cid in game["market"][tier]]
        slots.extend(["-"] * (4 - len(slots)))
        rows.append(f"L{tier}[{','.join(slots)}]")
    spn = [
        f"bank:{_counts(game['bank'])}",
        f"visible:{''.join(rows)}",
        "decks:" + ",".join(str(len(game["decks"][tier])) for tier in _TIERS),
        f"nobles:[{_ids(game['nobles'])}]",
    ]
    for seat, player in enumerate(game["players"]):
        public = set(player.get("public_reserved", ()))
        reserved = ",".join(f"{'' if cid in public else '?C'}{_number(cid)}" for cid in player["reserved"])
        spn.append(
            f"P{seat}:gems:{_counts(player['tokens'])};bonuses:{_counts(bonuses(player), include_gold=False)};"
            f"points:{score(player)};nobles:[{_ids(player['nobles'])}];"
            f"reserved:[{reserved}];bought:[{_ids(player['cards'])}]"
        )
    spn.append(str(game["current_player"]))
    return " | ".join(spn)


def _return_move(tokens):
    returned = _letters(tokens)
    if len(returned) != 1:
        raise ValueError("KIFU 的独立归还动作只能归还一枚宝石。")
    return f"return:{returned}"


def _move(before, after, action):
    kind = action["action"]
    if kind == "take":
        taken = f"take:{_letters(action['tokens'])}"
        returned = _letters(action.get("return_tokens", {}))
        return f"{taken}/return:{returned}" if returned else taken
    if kind == "return_tokens":
        return _return_move(action["tokens"])
    if kind == "choose_noble":
        return f"noble:N{_number(action['noble_id'])}"
    if kind == "pass":
        return "pass"

    cid = action.get("card_id")
    tier = str(CARDS[cid]["level"] if cid else action["level"])
    target = f"C{_number(cid)}" if cid else f"L{tier}"
    if kind == "buy":
        payment = action.get("payment")
        if payment is None:
            payment = default_payment(before["players"][action["player_id"]], cid)
        move = f"buy:{target}/pay:{_counts(payment)}"
    else:
        move = f"reserve:{target}"
    deck = before["decks"][tier]
    if len(after["decks"][tier]) < len(deck):
        move += f" # reveal:C{_number(deck[-1])}"
    return move


def _replay(game, actions):
    moves = []
    pending_take = False
    for step, data in enumerate(actions, 1):
        try:
            if not isinstance(data, dict):
                raise ValueError("行动须为 JSON 对象。")
            command = dict(data, revision=game["revision"])
            command.setdefault("player_id", game["current_player"])
            action = validate_action(command)
            after = apply_action(game, action, simulate=True, record_log=False)
            if pending_take:
                moves[-1] += f"/return:{_letters(action['tokens'])}"
            else:
                seat = action["player_id"]
                moves.append(f"P{seat} {_move(game, after, action)}")
                if action["action"] == "reserve" and any(action.get("return_tokens", {}).values()):
                    moves.append(f"P{seat} {_return_move(action['return_tokens'])}")
            pending_take = action["action"] == "take" and after["phase"] == "return_tokens"
            game = after
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"录像第 {step} 步转换失败，{error}") from error
    if pending_take:
        raise ValueError("录像停在拿取宝石后待归还。KIFU 需要把拿取和归还写在同一步，请归还后再导出。")
    return moves, game


def render_kifu(record, *, date=None, source_sha256=None):
    """Replay a Gemulator export and render its opening, moves and result."""
    initial, actions = record_components(record)
    initial["log"] = []
    initial.setdefault("id", "gemulator-kifu")
    initial.setdefault("revision", 1)
    _saved_board(initial)
    if initial["phase"] == "choose_noble":
        raise ValueError("KIFU 初始局面无法表示待选贵族，请从更早的局面导出。")

    moves, final = _replay(initial, actions)
    headers = ["Format: Splendor KIFU v1.2", "Players: 2"]
    for seat, player in enumerate(initial["players"]):
        name = " ".join(player["name"].splitlines())
        headers.append(f"Player{seat}: {name}")
    if date is not None:
        headers.append(f"Date: {date.isoformat(timespec='seconds')}")
    headers.append("Event: Gemulator")
    if source_sha256 is not None:
        headers.append(f"SourceSHA256: {source_sha256}")
    headers.extend((f"SourceBuild: Gemulator schema {record['schema']}", "Engine: Gemulator", "SimplePaymentMode: 0"))

    result = "ONGOING"
    if final["phase"] == "finished":
        winners = final["winners"]
        if not winners:
            raise ValueError("已结束的录像缺少对局结果。")
        result = "DRAW" if len(winners) == 2 else f"P{winners[0]}_WIN"
    scores = " ".join(f"P{seat}={score(player)}" for seat, player in enumerate(final["players"]))
    return "\n".join(
        [
            *headers,
            "",
            f"Position: {_position(initial)}",
            "",
            *(f"{i}. {move}" for i, move in enumerate(moves, 1)),
            "",
            f"Result: {result}",
            f"FinalScores: {scores}",
            f"TotalTurns: {final['players'][1]['turns']}",
            "",
        ]
    )


def _date(path):
    match = _EXPORT_DATE.fullmatch(path.stem)
    if match:
        return datetime.strptime(match[1], "%Y-%m-%dT%H-%M-%S-%fZ").replace(tzinfo=timezone.utc)
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="Gemulator JSON replay")
    parser.add_argument("-o", "--output", type=Path, help="Output path (default: the input with .kifu suffix)")
    args = parser.parse_args(argv)
    output = args.output or args.record.with_suffix(".kifu")
    try:
        if output.resolve() == args.record.resolve() or (output.exists() and output.samefile(args.record)):
            raise ValueError("输出路径不能与原录像相同。")
        data = args.record.read_bytes()
        text = render_kifu(
            json.loads(data.decode("utf-8-sig")), date=_date(args.record), source_sha256=hashlib.sha256(data).hexdigest()
        )
        output.write_text(text, encoding="utf-8", newline=os.linesep)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        parser.exit(1, f"转换失败，{error}\n")
    print(output)


if __name__ == "__main__":
    main()
