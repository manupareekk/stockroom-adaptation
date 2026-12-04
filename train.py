"""Fit a generic teacher-imitation policy, then adapt its floor coefficient."""
import argparse
import asyncio
import csv
import json
from collections import Counter

import numpy as np
from tqdm import tqdm

from sim import ASSET, DEV_GENERIC, DEV_TWIN, ROOT, make_trial, rollout

OUTPUT = ROOT / 'results'
COUNTS = (1, 4, 8, 16, 32, 64, 128)
TRAIN = {'base': (1000, 'generic'), 'adapted': (2000, 'twin'),
         'generic_continued': (1500, 'generic')}
RIDGE = 25.0  # Sum-of-squares penalty toward base, only during continuation.


def demonstrations(seeds, condition, label):
    data = []
    for seed in tqdm(seeds, desc=label, unit='episode'):
        out = rollout(make_trial(seed, condition), collect=True)
        data.append((np.asarray(out['observations']), np.asarray(out['commands'])))
    return data


def concatenate(trials):
    observations, commands = zip(*trials)
    return np.concatenate(observations), np.concatenate(commands)


def fit(x, y, base):
    if base is None:
        return np.linalg.lstsq(x, y, rcond=None)[0]
    weights = base.copy()
    flag = x[:, 2]
    residual = y - x[:, :2] @ base[:2]
    weights[2] = (flag @ residual + RIDGE * base[2]) / (flag @ flag + RIDGE)
    return weights


def mse(x, y, weights):
    limit = ASSET['robot']['yaw_limit']
    return float(np.mean((np.clip(x @ weights, -limit, limit) - y) ** 2))


def row_for(phase, count, x, y, dev, weights):
    return {'phase': phase, 'demonstrations': count, 'train_mse': mse(x, y, weights),
            'dev_mse': mse(*dev, weights), 'floor_weight': float(weights[2])}


async def main(capture=False):
    OUTPUT.mkdir(exist_ok=True)
    table = None
    if capture:
        import qualia
        table = qualia.table('site-nav-training', title='Navigation imitation learning curves', replace_own=True)
    dev = {condition: concatenate(demonstrations(seeds, condition, f'{condition} development'))
           for condition, seeds in [('generic', DEV_GENERIC), ('twin', DEV_TWIN)]}
    checkpoints, rows = {}, []
    for phase, (start, condition) in TRAIN.items():
        trials = demonstrations(range(start, start + COUNTS[-1]), condition, f'{phase} demonstrations')
        base = checkpoints.get('base')
        phase_rows = []
        if base is not None:
            x, y = concatenate(trials)
            initial = row_for(phase, 0, x, y, dev[condition], base)
            initial['train_mse'] = None
            phase_rows.append(initial)
        for n in COUNTS:
            x, y = concatenate(trials[:n])
            weights = fit(x, y, base)
            record = row_for(phase, n, x, y, dev[condition], weights)
            if not np.isfinite(list(weights) + [record['train_mse'], record['dev_mse']]).all():
                raise ValueError(f'Non-finite fit: {phase}, n={n}')
            phase_rows.append(record)
        checkpoints[phase] = weights
        rows.extend(phase_rows)
        (OUTPUT / 'checkpoints.json').write_text(json.dumps({k: v.tolist() for k, v in checkpoints.items()}, indent=2) + '\n')
        with (OUTPUT / 'training.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if table is not None:
            await table.write(phase_rows)
        print(f'{phase}: weights={weights.round(4)}, development MSE={phase_rows[-1]["dev_mse"]:.5f}', flush=True)
    if table is not None:
        print('Training table:', (await table.read())['table_id'])
    for condition, seeds in [('generic', DEV_GENERIC), ('twin', DEV_TWIN)]:
        for phase, weights in checkpoints.items():
            outcomes = Counter(rollout(make_trial(seed, condition), weights)['outcome'] for seed in seeds)
            print(f'Development {condition} / {phase}: {dict(outcomes)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true', help='Write the Qualia training table')
    asyncio.run(main(parser.parse_args().capture))
