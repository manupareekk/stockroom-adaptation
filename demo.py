"""Render two MP4s on the same held-out seed plus a trajectory overlay."""
import argparse
import csv
import json

import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from tqdm import tqdm

from plot_results import PHASES, save
from sim import ASSET, CENTER, DT, H, R, TEST, W, make_trial, rollout
from train import OUTPUT

FPS = 20


def default_seed():
    with (OUTPUT / 'episodes.csv').open(newline='') as handle:
        rows = {(int(r['seed']), r['policy']): r['outcome'] for r in csv.DictReader(handle)
                if r['condition'] == 'twin'}
    return next(s for s in TEST if rows[s, 'base'] == 'collision' and rows[s, 'adapted'] == 'success')


def background(ax, trial):
    light = ASSET['lighting']['ambient_relative']
    ax.set_facecolor((.84 + .12 * light, .85 + .12 * light, .87 + .12 * light))
    ax.axvspan(*trial.patch, facecolor='#f6d69c', alpha=.65)
    ax.text(3.25, .24, 'Receiving mat: leftward yaw drift', ha='left', va='center', fontsize=9)
    ax.axhline(CENTER, color='#78818a', ls=':', lw=1, alpha=.85)
    for name, x0, y0, x1, y1 in trial.boxes:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor='#d5dde4', edgecolor='#5f6c79'))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, name, ha='center', va='center', fontsize=9)
    tol = ASSET['goal_y_tolerance']
    gx = ASSET['goal_x']
    ax.add_patch(Rectangle((gx, CENTER - tol), W - gx, 2 * tol, facecolor='#b4dfbd', alpha=.8))
    ax.text(8.8, CENTER, 'Goal', ha='right', va='center', fontsize=9)
    ax.set(xlim=(0, W), ylim=(0, H), aspect='equal', xlabel='Room x [m]', ylabel='Room y [m]')


def overlay(trial, runs):
    fig, ax = plt.subplots(figsize=(8.8, 4.7), layout='constrained')
    background(ax, trial)
    for policy, out in runs.items():
        label, color = PHASES[policy]
        st = np.array(out['states'])
        ax.plot(st[:, 0], st[:, 1], color=color, label=label, lw=2.2)
        ax.plot(*st[-1, :2], marker='x' if out['hit'] else 'o', color=color, ms=7)
    ax.set_title(f'Paired stockroom trajectories | held-out seed {trial.seed}')
    ax.legend(loc='upper center', ncols=2, frameon=False)
    save(fig, 'paired-trajectories.png')


def render(trial, policy, out, total_steps):
    label, color = PHASES[policy]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=100)
    fig.subplots_adjust(left=.09, right=.98, bottom=.10, top=.88)
    background(ax, trial)
    ax.set_title(f'{label} | stockroom holdout {trial.seed}', pad=13)
    trail, = ax.plot([], [], color=color, lw=1.8)
    heading, = ax.plot([], [], color='white', lw=1.5, zorder=5)
    robot = Circle(trial.start[:2], R['radius'], facecolor=color, edgecolor='white', zorder=4)
    ax.add_patch(robot)
    caption = fig.text(.095, .92, '', fontsize=10, color='#202c37')
    states = np.array(out['states'])
    writer = imageio_ffmpeg.write_frames(str(OUTPUT / f'demo-{policy}.mp4'), fig.canvas.get_width_height(),
                                         fps=FPS, codec='libx264', pix_fmt_in='rgb24',
                                         output_params=['-movflags', '+faststart'])
    writer.send(None)
    try:
        for frame in tqdm(range(total_steps + FPS + 1), desc=f'{label} video', unit='frame'):
            i = min(frame, len(states) - 1)
            x, y, angle, _ = states[i]
            robot.center = x, y
            trail.set_data(states[:i + 1, 0], states[:i + 1, 1])
            heading.set_data([x, x + .15 * np.cos(angle)], [y, y + .15 * np.sin(angle)])
            message = 'Navigating'
            if i == len(states) - 1:
                message = f"Collision: {out['hit']}" if out['hit'] else out['outcome'].capitalize()
            caption.set_text(f'{i * DT:4.2f} s  |  {message}')
            fig.canvas.draw()
            writer.send(np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).tobytes())
    finally:
        writer.close()
        plt.close(fig)


def main(seed):
    chosen = default_seed() if seed is None else seed
    if chosen not in TEST:
        raise ValueError('Demos must use a held-out test seed.')
    trial = make_trial(chosen, 'twin')
    weights = json.loads((OUTPUT / 'checkpoints.json').read_text())
    runs = {policy: rollout(trial, weights[policy], trace=True) for policy in ('base', 'adapted')}
    overlay(trial, runs)
    steps = max(out['steps'] for out in runs.values())
    for policy, out in runs.items():
        render(trial, policy, out, steps)
    info = {'seed': chosen, 'selection': 'lowest rescued holdout seed' if seed is None else 'explicit seed',
            'outcomes': {p: {k: out[k] for k in ('outcome', 'hit', 'steps')} for p, out in runs.items()}}
    (OUTPUT / 'demo.json').write_text(json.dumps(info, indent=2) + '\n')
    print(info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int)
    main(parser.parse_args().seed)
