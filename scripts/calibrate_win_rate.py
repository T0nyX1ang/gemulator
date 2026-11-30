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


FIELDS = ('win_rate_advantage_weight', 'win_rate_score_bias', 'win_rate_draw_margin')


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
    space = json.loads((ROOT / 'training/config/ai_training_space.json').read_text(encoding='utf-8'))
    bounds = {r['path']: (r['minimum'], r['maximum']) for r in space if r['path'] in FIELDS}
    if set(bounds) != set(FIELDS):
        raise ValueError('Calibration bounds are missing from the shared training-space configuration')
    fitted = []
    metrics = []
    for seat in (0, 1):
        values = fit_coefficients(datasets['train'][seat], [bounds[name] for name in FIELDS])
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
               draws=sum(len(r['winners'])==2 for r in games), metrics=metrics, bounds=bounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--games', type=int, default=256)
    parser.add_argument('--jobs', type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--worlds', type=int, help='Override the standard sample count for a new run')
    parser.add_argument('--params', type=Path, default=ROOT / 'config/ai_params_best.json')
    parser.add_argument('--fit', action='store_true', help='Fit only on the saved training split; report the untouched validation split')
    args = parser.parse_args()
    if args.games < 1 or args.jobs < 1 or (args.worlds is not None and args.worlds < 1):
        parser.error('games, jobs and worlds must be positive')
    fit(args) if args.fit else generate(args)


if __name__ == '__main__':
    main()
