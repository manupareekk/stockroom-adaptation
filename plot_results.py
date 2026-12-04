"""Render portable, publication-ready plots from saved results; no retraining."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from train import OUTPUT

BASE, ADAPTED, CONTINUED = '#27577a', '#b24515', '#525355'
PHASES = {'base': ('Generic base', BASE), 'adapted': ('Twin-adapted', ADAPTED),
          'generic_continued': ('Generic continuation', CONTINUED)}


def read(name):
    with (OUTPUT / name).open(newline='') as handle:
        return list(csv.DictReader(handle))


def save(fig, name):
    fig.savefig(OUTPUT / name, dpi=150, bbox_inches='tight')
    plt.close(fig)


def training_plot():
    rows = read('training.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.55), layout='constrained')
    for phase, (label, color) in PHASES.items():
        selected = [r for r in rows if r['phase'] == phase]
        x = [int(r['demonstrations']) for r in selected]
        if phase == 'adapted':
            a.plot(x, [float(r['dev_mse']) for r in selected], 'o-', color=color, ms=4)
        if phase != 'base':
            style = '-' if phase == 'adapted' else '--'
            b.plot(x, [float(r['floor_weight']) for r in selected], marker='o', ms=4,
                   linestyle=style, label=label, color=color)
    a.set(title='Imitation error on twin development data', ylabel='Yaw-rate MSE [(rad/s)²]', ylim=(0, None))
    b.set(title='Learned floor steering offset', ylabel='Offset [rad/s]')
    b.legend(loc='center right', frameon=False, fontsize=9)
    for ax in (a, b):
        ax.set(xlabel='Additional demonstrations [episodes]', xticks=[0, 32, 64, 96, 128])
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
    save(fig, 'training.png')


def evaluation_plot():
    rows = {(r['condition'], r['policy']): r for r in read('summary.csv')}
    levels = {'generic': 'Generic scenes', 'wide_matched': 'Wide aisle + neutral floor',
              'geometry_only': 'Tight aisle + neutral floor', 'contact_only': 'Wide aisle + site drift',
              'twin': 'Tight aisle + site drift (twin)'}
    fig, ax = plt.subplots(figsize=(8.7, 4.5), layout='constrained')
    pos = np.arange(len(levels))
    for k, (phase, (label, color)) in enumerate(PHASES.items()):
        rs = [rows[condition, phase] for condition in levels]
        means, lo, hi = [100 * np.array([float(r[key]) for r in rs])
                         for key in ('success_rate', 'wilson_lo', 'wilson_hi')]
        ax.errorbar(means, pos + (k - 1) * .22, xerr=(np.maximum(means - lo, 0), np.maximum(hi - means, 0)),
                    fmt=['o', 's', '^'][k], capsize=3, color=color, label=label, ms=5)
    ax.set(yticks=pos, yticklabels=list(levels.values()), xlim=(0, 103), ylim=(len(pos)-0.55, -0.55),
           xticks=np.arange(0, 101, 20), xlabel='Success [%] with 95% Wilson interval',
           title='Held-out navigation success (400 trials per policy and condition)')
    ax.grid(axis='x', alpha=.25)
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    save(fig, 'evaluation.png')


def failure_plot():
    rows = [r for r in read('summary.csv') if r['condition'] == 'twin']
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout='constrained')
    outcomes = ('north_rack', 'south_rack', 'other', 'timeouts')
    for i, r in enumerate(rows):
        counts = [int(r['north_rack']), int(r['south_rack']),
                  int(r['other_collisions']) + int(r['wall']), int(r['timeouts'])]
        bars = ax.bar(np.arange(len(outcomes)) + (i - 1) * .22, counts, .20,
                      color=PHASES[r['policy']][1], label=PHASES[r['policy']][0])
        ax.bar_label(bars, labels=[str(value) if value else '' for value in counts], padding=3, fontsize=9)
    ax.set(xticks=range(len(outcomes)), xticklabels=['North rack', 'South rack', 'Other collision', 'Timeout'],
           ylabel='Failures [episodes]', title='Failure modes in the stockroom twin (400 trials per policy)')
    ax.set_ylim(0, max(20, ax.get_ylim()[1] * 1.13))
    ax.legend(frameon=False, loc='upper right', fontsize=9)
    ax.grid(axis='y', alpha=.25)
    ax.set_axisbelow(True)
    save(fig, 'failure-modes.png')


if __name__ == '__main__':
    training_plot()
    evaluation_plot()
    failure_plot()
