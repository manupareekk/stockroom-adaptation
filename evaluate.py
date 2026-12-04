"""Evaluate all policies on identical held-out seed manifests and save raw trials."""
import argparse
import asyncio
from collections import Counter
import csv
from hashlib import sha256
import json
from math import comb, sqrt

import numpy as np
from tqdm import tqdm

from sim import CONDITIONS, ROOT, TEST, make_trial, rollout
from train import OUTPUT

POLICIES = ('base', 'adapted', 'generic_continued')
COLLIDERS = {'north rack': 'north_rack', 'south rack': 'south_rack', 'wall': 'wall'}


def write_csv(path, records):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def wilson(k, n):
    p, z = k / n, 1.959963984540054
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def summarize(condition, policy, rows, reference, bootstrap_indices):
    assert [r['seed'] for r in rows] == [r['seed'] for r in reference]
    outcome = Counter(r['outcome'] for r in rows)
    hits = Counter(r['hit'] for r in rows if r['outcome'] == 'collision')
    collisions = {label: hits[key] for key, label in COLLIDERS.items()}
    collisions['other_collisions'] = outcome['collision'] - sum(collisions.values())
    n = len(rows)
    lo, hi = wilson(outcome['success'], n)
    ok = np.array([r['outcome'] == 'success' for r in rows], dtype=int)
    base_ok = np.array([r['outcome'] == 'success' for r in reference], dtype=int)
    diff = ok - base_ok
    up, down = int((diff > 0).sum()), int((diff < 0).sum())
    n_discordant = up + down
    pvalue = min(1., 2 * sum(comb(n_discordant, i) for i in range(min(up, down) + 1)) / 2**n_discordant)
    left, right = np.quantile(diff[bootstrap_indices].mean(axis=1), [0.025, 0.975])
    return {'condition': condition, 'policy': policy, 'episodes': n,
            'successes': outcome['success'], 'collisions': outcome['collision'],
            'timeouts': outcome['timeout'], **collisions,
            'success_rate': float(ok.mean()), 'wilson_lo': lo, 'wilson_hi': hi,
            'delta_vs_base': float(diff.mean()), 'paired_lo': float(left), 'paired_hi': float(right),
            'rescued': up, 'regressed': down, 'mcnemar_p': pvalue}


async def main(capture=False):
    checkpoint_file = OUTPUT / 'checkpoints.json'
    weights = json.loads(checkpoint_file.read_text())
    idx = np.random.default_rng(733).integers(0, len(TEST), size=(10_000, len(TEST)))
    all_rows, summary = [], []
    for condition in CONDITIONS:
        grouped = {p: [] for p in POLICIES}
        for seed in tqdm(TEST, desc=condition, unit='paired trial'):
            trial = make_trial(seed, condition)
            for policy in POLICIES:
                out = rollout(trial, weights[policy])
                row = {'condition': condition, 'policy': policy, 'seed': seed,
                       'start_x': trial.start[0], 'start_y': trial.start[1],
                       'start_heading': trial.start[2], 'drift_rad_s': trial.bias,
                       **{key: out[key] for key in ('outcome', 'hit', 'steps', 'final_x')}}
                grouped[policy].append(row)
                all_rows.append(row)
        for policy, rows in grouped.items():
            summary.append(summarize(condition, policy, rows, grouped['base'], idx))
    write_csv(OUTPUT / 'episodes.csv', all_rows)
    write_csv(OUTPUT / 'summary.csv', summary)
    inputs = ('assets/scenes.json', 'sim.py', 'train.py', 'evaluate.py', 'results/checkpoints.json')
    manifest = {'seed_start_inclusive': TEST.start, 'seed_stop_exclusive': TEST.stop,
                'bootstrap_seed': 733, 'bootstrap_replicates': len(idx),
                'sha256': {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs}}
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if capture:
        import qualia
        table = qualia.table('site-nav-eval', title='Paired navigation holdout results', replace_own=True)
        await table.write(summary)
        captured = await table.read()
        print('Evaluation table:', captured['table_id'])
        shown_rows = captured['rows']
    else:
        shown_rows = summary
    for entry in shown_rows:
        print(f"{entry['condition']:14s} {entry['policy']:18s} {entry['successes']}/{entry['episodes']}; "
              f"north hits: {entry['north_rack']}; Δ: {entry['delta_vs_base']:+.1%} "
              f"[{entry['paired_lo']:+.1%}, {entry['paired_hi']:+.1%}]")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true', help='Write the Qualia evaluation table')
    asyncio.run(main(parser.parse_args().capture))
