"""Dependency-free, frozen self-play data for win-probability calibration."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    temporary.replace(path)


def worker(task):
    frozen, spec, directory = task
    sys.path.insert(0, frozen)
    os.environ['gemulator_ai_workers'] = '1'
    from training.training_matches import play_game
    target = Path(directory) / (spec['id'] + '.json')
    return json.loads(target.read_text(encoding='utf-8')) if target.exists() else play_game(spec, directory)


def generate(args):
    run = args.run.resolve()
    path = run / 'manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest['games'] != args.games or (args.seed is not None and args.seed != manifest['seed']):
            raise ValueError('Resume requires the original game count and seed')
        if args.worlds is not None and manifest.get('worlds', 2) != args.worlds:
            raise ValueError('Resume requires the original sample count')
    else:
        files = {}
        for folder in ('gemulator', 'training'):
            for source in sorted((ROOT / folder).rglob('*.py')):
                relative = source.relative_to(ROOT)
                target = run / 'frozen' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                data = source.read_bytes()
                target.write_bytes(data)
                files[relative.as_posix()] = hashlib.sha256(data).hexdigest()
        policies = json.loads(args.params.read_text(encoding='utf-8'))
        raw = policies if isinstance(policies, list) else [policies]
        counts = {p.get('levels', {}).get('standard', {}).get('worlds', 12) for p in raw}
        if args.worlds is None and len(counts) != 1:
            raise ValueError('Both seats must use the same standard sample count, or specify --worlds')
        worlds = args.worlds if args.worlds is not None else counts.pop()
        manifest = dict(games=args.games, seed=secrets.randbits(128) if args.seed is None else args.seed,
                        worlds=worlds, policies=policies, files=files,
                        source_id=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
        write_json(path, manifest)
    frozen = str(run / 'frozen')
    sys.path.insert(0, frozen)
    from training.training_matches import game_spec
    from gemulator.ai.params import player_params
    policies = [p.to_dict() for p in player_params(manifest['policies'])]
    for policy in policies:
        policy['max_nodes'] = None
        policy['levels']['standard'] = dict(seconds=None, worlds=manifest.get('worlds', 2), beam=None, roots=None, depth=2)
    directory = run / 'games'
    directory.mkdir(exist_ok=True)
    results, attempt = [], 0
    with ProcessPoolExecutor(max_workers=min(args.jobs, os.cpu_count() or 1)) as pool:
        while len([r for r in results if r['status'] == 'finished']) < args.games:
            needed = args.games - sum(r['status'] == 'finished' for r in results)
            tasks = []
            for index in range(attempt, attempt + needed):
                seed = int.from_bytes(hashlib.sha256(f"{manifest['seed']}:{index}".encode()).digest(), 'big')
                spec = game_spec(manifest['source_id'], seed,
                                 [dict(level='standard', params=p) for p in policies], max_turns=300)
                tasks.append((frozen, spec, str(directory)))
            attempt += needed
            if attempt > args.games * 2:
                raise RuntimeError('Too many unfinished games; inspect saved games')
            for future in as_completed([pool.submit(worker, task) for task in tasks]):
                result = future.result()
                results.append(result)
                if len(results) % 16 == 0 or len(results) == attempt:
                    write_json(run / 'results.json', results)
                print(json.dumps(dict(finished=sum(r['status'] == 'finished' for r in results),
                                      target=args.games, attempted=len(results), winners=result['winners'])), flush=True)
    print(json.dumps(dict(finished=sum(r['status'] == 'finished' for r in results),
                         first_wins=sum(r['winners'] == [0] for r in results),
                         second_wins=sum(r['winners'] == [1] for r in results),
                         draws=sum(r['winners'] == [0, 1] for r in results))), flush=True)


# These bounds belong to the outcome fit, independently of strategy mutation.
CALIBRATION_BOUNDS = {
    'win_rate_advantage_weight': (0.05, 16),
    'win_rate_score_bias': (-8, 8),
    'win_rate_draw_margin': (0, 4),
}
FIELDS = tuple(CALIBRATION_BOUNDS)


def fit_coefficients(rows, bounds):
    """Three-dimensional bounded coordinate likelihood fit; no numerical deps."""
    grouped = {}
    for signal, label, weight in rows:
        key = (signal, label)
        grouped[key] = grouped.get(key, 0) + weight
    data = [(x, y, w) for (x, y), w in grouped.items()]

    def loss(values):
        slope, bias, margin = values
        total = 0
        for signal, label, weight in data:
            z = slope * signal + bias
            if label == 0:
                cost = math.log1p(math.exp(margin - z))
            elif label == 2:
                cost = math.log1p(math.exp(margin + z))
            else:
                probability = math.sinh(margin) / (math.cosh(z) + math.cosh(margin)) if margin > 0 else 0
                cost = -math.log(max(1e-12, probability))
            total += weight * cost
        return total

    values = [min(maximum, max(minimum, initial))
              for initial, (minimum, maximum) in zip((5.0, 0.0, 0.01), bounds)]
    prior = loss(values)
    for _ in range(30):
        for index, (minimum, maximum) in enumerate(bounds):
            left, right = minimum, maximum
            ratio = (math.sqrt(5) - 1) / 2
            a, b = right - ratio * (right - left), left + ratio * (right - left)
            def at(point):
                trial = values.copy()
                trial[index] = point
                return loss(trial)
            va, vb = at(a), at(b)
            for _ in range(28):
                if va < vb:
                    right, b, vb = b, a, va
                    a = right - ratio * (right - left)
                    va = at(a)
                else:
                    left, a, va = a, b, vb
                    b = left + ratio * (right - left)
                    vb = at(b)
            candidate = (left + right) / 2
            if at(candidate) < loss(values):
                values[index] = candidate
        current = loss(values)
        if abs(prior - current) < 1e-8:
            break
        prior = current
    return dict(zip(FIELDS, values))


def validation_split(games):
    # Stratify whole games, keeping rare draws in both sets when possible.
    strata = [[r for r in games if r['winners'] == winners] for winners in ([0], [1], [0, 1])]
    validation_count = len(games) // 4
    allocation = [len(s) // 4 for s in strata]
    if len(strata[2]) >= 2:
        allocation[2] = max(1, allocation[2])
    while sum(allocation) < validation_count:
        index = max(range(3), key=lambda i: len(strata[i]) / 4 - allocation[i])
        allocation[index] += 1
    while sum(allocation) > validation_count:
        index = max(range(2), key=lambda i: allocation[i] - len(strata[i]) / 4)
        allocation[index] -= 1
    validation_ids = set()
    for rows, count in zip(strata, allocation):
        rows.sort(key=lambda r: hashlib.sha256(f"calibration-split:{r['seed']}".encode()).digest())
        validation_ids.update(r['match_id'] for r in rows[:count])
    return validation_ids


def fit(args):
    sys.path.insert(0, str(ROOT))
    from gemulator.ai.core import score_win_rate
    from gemulator.ai.params import player_params, normalize_params
    from gemulator import engine
    from training.training_matches import apply_turn
    run = args.run.resolve()
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    results = json.loads((run / 'results.json').read_text(encoding='utf-8'))
    games = [r for r in results if r['status'] == 'finished']
    if len(games) != manifest['games'] or len({r['seed'] for r in games}) != len(games):
        raise ValueError('Calibration requires all distinct completed games')
    validation_ids = validation_split(games)
    policies = player_params(manifest['policies'])
    datasets = {name: [[], []] for name in ('train', 'validation')}
    positions = []
    for result in games:
        journal = run / 'games' / (result['match_id'] + '.turns.jsonl')
        turns = {r['turn']: r for r in map(json.loads, journal.read_text(encoding='utf-8').splitlines())}
        ordered = [turns[i] for i in sorted(turns)]
        counts = [sum(row['actor'] == seat for row in ordered) for seat in (0, 1)]
        split = 'validation' if result['match_id'] in validation_ids else 'train'
        game = engine.new_game(seed=result['seed'])
        for row in ordered:
            actor = row['actor']
            assert actor == game['current_player']
            assert row['stats']['full_width'] and row['stats']['samples'] == manifest.get('worlds', 2)
            assert row['stats']['depth'] in (1, 2) and row['stats']['budget_seconds'] is None
            score = row['stats']['value']
            signal = math.tanh(score / policies[actor].world_value_scale)
            label = 1 if len(result['winners']) == 2 else 0 if result['winners'] == [actor] else 2
            datasets[split][actor].append((signal, label, 1 / counts[actor]))
            positions.append(dict(game=result['match_id'], split=split, actor=actor, score=score, label=label))
            game, _ = apply_turn(game, row['action'])
            assert [engine.score(p) for p in game['players']] == row['scores']
        assert game['phase'] == 'finished' and game['winners'] == result['winners']
    fitted = []
    metrics = []
    for seat in (0, 1):
        values = fit_coefficients(datasets['train'][seat], CALIBRATION_BOUNDS.values())
        config = policies[seat].to_dict()
        config.update(values)
        policy = normalize_params(config)
        fitted.append(config)
        item = dict(seat=seat, parameters=values, metrics={})
        training = datasets['train'][seat]
        prior_weight = sum(w for _, _, w in training)
        prior = [sum(w for _, y, w in training if y == k) / prior_weight for k in (0, 1, 2)]
        for split in ('train', 'validation'):
            rows = datasets[split][seat]
            total = sum(w for _, _, w in rows)
            nll = brier = baseline_nll = baseline_brier = 0
            previous_nll = previous_brier = 0
            bins = [dict(weight=0.0, predicted=0.0, observed=0.0) for _ in range(5)]
            for signal, label, weight in rows:
                # Invert the known normalization only for the shared runtime
                # mapping; saturated terminal search signals use finite limits.
                score = policies[seat].world_value_scale * math.atanh(max(-1 + 1e-12, min(1 - 1e-12, signal)))
                result = score_win_rate(score, seat, policy)
                predicted = [result['probabilities'][seat], result['probabilities'][2], result['probabilities'][1-seat]]
                previous = score_win_rate(score, seat, policies[seat])['probabilities']
                previous = [previous[seat], previous[2], previous[1-seat]]
                nll -= weight * math.log(max(1e-12, predicted[label]))
                previous_nll -= weight * math.log(max(1e-12, previous[label]))
                baseline_nll -= weight * math.log(max(1e-12, prior[label]))
                brier += weight * sum((p - (label == i)) ** 2 for i, p in enumerate(predicted))
                previous_brier += weight * sum((p - (label == i)) ** 2 for i, p in enumerate(previous))
                baseline_brier += weight * sum((p - (label == i)) ** 2 for i, p in enumerate(prior))
                bucket = bins[min(4, int(predicted[0] * 5))]
                bucket['weight'] += weight
                bucket['predicted'] += weight * predicted[0]
                bucket['observed'] += weight * (label == 0)
            item['metrics'][split] = dict(positions=len(rows), game_weight=total, nll=nll/total, brier=brier/total,
                                          previous_nll=previous_nll/total, previous_brier=previous_brier/total,
                                          baseline_nll=baseline_nll/total, baseline_brier=baseline_brier/total,
                                          reliability_bins=[dict(mean_prediction=b['predicted']/b['weight'], observed_win_fraction=b['observed']/b['weight'], weight=b['weight']) for b in bins if b['weight']])
        metrics.append(item)
        print(json.dumps(dict(seat=seat, parameters=values, metrics=item['metrics']['validation'])), flush=True)
    write_json(run / 'positions.json', positions)
    write_json(run / 'calibrated-best.json', fitted)
    write_json(run / 'calibration.json', dict(games=len(games), depth=2, worlds=manifest.get('worlds', 2), training_games=len(games)-len(validation_ids),
               validation_games=len(validation_ids), validation_ids=sorted(validation_ids),
               first_wins=sum(r['winners']==[0] for r in games), second_wins=sum(r['winners']==[1] for r in games),
               draws=sum(len(r['winners'])==2 for r in games), metrics=metrics, bounds=CALIBRATION_BOUNDS))


def fit_symmetric(args):
    """Re-score a fixed subset of recorded games without changing their play."""
    sys.path.insert(0, str(ROOT))
    from gemulator import engine
    from gemulator.ai.core import _outcome_probabilities, public_seat_scores, score_win_rate
    from gemulator.ai.params import player_params
    from training.training_matches import apply_turn

    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))

    source = args.fit_symmetric.resolve()
    manifest = read(source / 'manifest.json')
    if manifest.get('worlds', 2) != 12:
        raise ValueError('This calibration requires standard games with 12 worlds')
    holdout = set(read(source / 'calibration.json')['validation_ids'])
    completed = [row for row in read(source / 'results.json') if row['status'] == 'finished']
    use_full_run = args.games == manifest['games']
    candidates = completed if use_full_run else [row for row in completed if row['match_id'] in holdout]
    # Proportional outcome quotas keep the small sample close to the holdout.
    strata = [[row for row in candidates if row['winners'] == winners] for winners in ([0], [1], [0, 1])]
    if len(candidates) < args.games or len({row['seed'] for row in candidates}) != len(candidates):
        raise ValueError('Too few distinct completed games for the requested calibration sample')
    quotas = [len(rows) * args.games / len(candidates) for rows in strata]
    counts = [int(quota) for quota in quotas]
    for index in sorted(range(3), key=lambda i: quotas[i] - counts[i], reverse=True)[:args.games - sum(counts)]:
        counts[index] += 1
    games = []
    for rows, count in zip(strata, counts):
        rows.sort(key=lambda row: hashlib.sha256(f"symmetric-score-v1:{row['seed']}".encode()).digest())
        games.extend(rows[:count])
    if use_full_run:
        if len(games) != len(completed) or len(holdout) != len(games) // 4 or not holdout.issubset(
                row['match_id'] for row in games):
            raise ValueError('The completed run does not match its original validation split')
        validation_ids = holdout
    else:
        validation_ids = validation_split(games)
    policies = player_params(read(args.params))
    frozen = player_params(manifest['policies'])
    for current, recorded in zip(policies, frozen):
        current_fields = current.to_dict()
        if any(current_fields[key] != value for key, value in recorded.to_dict().items() if key not in FIELDS):
            raise ValueError('The selected scoring policy differs from the self-play policy')
    positions = []
    datasets = {'train': [], 'validation': []}
    for index, result in enumerate(games, 1):
        journal = source / 'games' / (result['match_id'] + '.turns.jsonl')
        turns = {row['turn']: row for row in map(json.loads, journal.read_text(encoding='utf-8').splitlines())}
        split = 'validation' if result['match_id'] in validation_ids else 'train'
        label = 1 if result['winners'] == [0, 1] else 0 if result['winners'] == [0] else 2
        game = engine.new_game(seed=result['seed'])
        weight = 1 / len(turns)
        for turn, row in sorted(turns.items()):
            stats, actor = row['stats'], row['actor']
            assert actor == game['current_player'] and stats['samples'] == 12 and stats['full_width']
            assert stats['depth'] in (1, 2) and stats['budget_seconds'] is None
            scores, signal, samples = public_seat_scores(engine.snapshot(game, actor), policies)
            previous = score_win_rate(stats['value'], actor, policies[actor])['probabilities']
            datasets[split].append((signal, label, weight, previous))
            positions.append(dict(game=result['match_id'], split=split, turn=turn, actor=actor,
                                  scores=scores, signal=signal, label=label, samples=samples))
            game, _ = apply_turn(game, row['action'])
            assert [engine.score(p) for p in game['players']] == row['scores']
        assert len(turns) == result['turns'] and game['phase'] == 'finished' and game['winners'] == result['winners']
        if index % 32 == 0:
            print(json.dumps(dict(replayed=index, target=args.games)), flush=True)

    training = [(signal, label, weight) for signal, label, weight, _ in datasets['train']]
    coefficients = fit_coefficients(training, CALIBRATION_BOUNDS.values())
    slope, bias, margin = (coefficients[name] for name in FIELDS)
    training_weight = sum(weight for _, _, weight in training)
    prior = [sum(weight for _, outcome, weight in training if outcome == label) / training_weight
             for label in (0, 2, 1)]
    metrics = {}
    for split, rows in datasets.items():
        totals = {name: [0.0, 0.0] for name in ('symmetric', 'previous', 'prior')}
        total_weight = sum(weight for _, _, weight, _ in rows)
        for signal, outcome, weight, previous in rows:
            label = (0, 2, 1)[outcome]
            prediction = _outcome_probabilities(slope * signal + bias, margin)
            for name, probabilities in zip(totals, (prediction, previous, prior)):
                totals[name][0] -= weight * math.log(max(1e-12, probabilities[label]))
                totals[name][1] += weight * sum((p - (label == i)) ** 2 for i, p in enumerate(probabilities))
        metrics[split] = {name: dict(nll=nll / total_weight, brier=brier / total_weight)
                          for name, (nll, brier) in totals.items()}

    fitted = [dict(policy.to_dict(), **coefficients) for policy in policies]
    run = args.run.resolve()
    report = dict(model='symmetric_score_conversion', source=str(source), source_id=manifest['source_id'],
                  split='original_holdout' if use_full_run else 'sampled_holdout',
                  depth=2, worlds=12, games=len(games), training_games=len(games)-len(validation_ids),
                  validation_games=len(validation_ids), positions=len(positions), parameters=coefficients, bounds=CALIBRATION_BOUNDS,
                  outcomes=dict(zip(('first_wins', 'second_wins', 'draws'), counts)), metrics=metrics,
                  matches=[dict(id=row['match_id'], seed=row['seed'], winners=row['winners'],
                                split='validation' if row['match_id'] in validation_ids else 'train') for row in games])
    write_json(run / 'positions.json', positions)
    write_json(run / 'calibrated-best.json', fitted)
    write_json(run / 'calibration.json', report)
    print(json.dumps(dict(parameters=coefficients, validation=metrics['validation'], outcomes=report['outcomes'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--games', type=int, default=256)
    parser.add_argument('--jobs', type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--worlds', type=int, help='Override the standard sample count for a new run')
    parser.add_argument('--params', type=Path, default=ROOT / 'config/ai_params_best.json')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fit', action='store_true', help='Fit only on the saved training split; report the untouched validation split')
    mode.add_argument('--fit-symmetric', type=Path, metavar='SOURCE_RUN', help='Fit a shared formula on both public seat scores from a prior run')
    args = parser.parse_args()
    if args.games < 1 or args.jobs < 1 or (args.worlds is not None and args.worlds < 1):
        parser.error('games, jobs and worlds must be positive')
    if args.fit_symmetric:
        if args.games < 4:
            parser.error('Symmetric calibration requires at least four games')
        fit_symmetric(args)
    elif args.fit:
        fit(args)
    else:
        generate(args)


if __name__ == '__main__':
    main()
