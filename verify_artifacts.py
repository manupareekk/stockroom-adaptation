"""Check the packaged evaluation, source fingerprints and media from disk."""
import csv
from collections import Counter
from hashlib import sha256
import json
import re

import imageio_ffmpeg

from demo import FPS, default_seed
from evaluate import POLICIES
from sim import CONDITIONS, ROOT, TEST
from train import OUTPUT


def records(name):
    with (OUTPUT / name).open(newline='') as handle:
        return list(csv.DictReader(handle))


def verify():
    manifest = json.loads((OUTPUT / 'manifest.json').read_text())
    assert (manifest['seed_start_inclusive'], manifest['seed_stop_exclusive']) == (TEST.start, TEST.stop)
    for name, digest in manifest['sha256'].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    checkpoints = json.loads((OUTPUT / 'checkpoints.json').read_text())
    assert all(checkpoints[p][:2] == checkpoints['base'][:2] for p in POLICIES)
    data = records('episodes.csv')
    by_id = {(r['condition'], r['policy'], int(r['seed'])): r for r in data}
    assert len(data) == len(by_id) == len(CONDITIONS) * len(POLICIES) * len(TEST)
    summary = {(r['condition'], r['policy']): r for r in records('summary.csv')}
    for condition in CONDITIONS:
        for policy in POLICIES:
            counts = Counter()
            for seed in TEST:
                row = by_id[condition, policy, seed]
                base = by_id[condition, 'base', seed]
                for field in ('start_x', 'start_y', 'start_heading', 'drift_rad_s'):
                    assert row[field] == base[field], (condition, policy, seed, field)
                counts[row['outcome']] += 1
            row = summary[condition, policy]
            assert int(row['episodes']) == len(TEST)
            assert int(row['successes']) == counts['success']
            assert int(row['collisions']) == counts['collision']
            assert int(row['timeouts']) == counts['timeout']
            assert float(row['success_rate']) == counts['success'] / len(TEST)
    base, adapted = (float(summary['twin', p]['success_rate']) for p in ('base', 'adapted'))
    readme = (ROOT / 'README.md').read_text()
    assert f'{base:.2%} → {adapted:.0%}' in readme.splitlines()[0]
    for target in re.findall(r'\]\(([^)]+)\)', readme):
        assert (ROOT / target).is_file(), target
    demo = json.loads((OUTPUT / 'demo.json').read_text())
    if demo['selection'] == 'lowest rescued holdout seed':
        assert demo['seed'] == default_seed()
    expected_frames = max(result['steps'] for result in demo['outcomes'].values()) + FPS + 1
    for policy, info in demo['outcomes'].items():
        raw = by_id['twin', policy, demo['seed']]
        assert info['outcome'] == raw['outcome'] and info['steps'] == int(raw['steps'])
        frames = imageio_ffmpeg.read_frames(str(OUTPUT / f'demo-{policy}.mp4'))
        try:
            metadata = next(frames)
            assert metadata['fps'] == FPS and metadata['size'] == (800, 480)
            assert sum(1 for _ in frames) == expected_frames
        finally:
            frames.close()
    print(f'Verified {len(data)} episodes, {len(summary)} summaries, {expected_frames} decoded frames per demo, and all README links.')


if __name__ == '__main__':
    verify()
