"""Plot A2 v3 duel-stage training curves from the runs' log.jsonl files.

Rolling means over training updates, per seed:
  - voided-game fraction (shared numerical-fault rule; scored -1 for both in training only)
  - targeted hit rate per public goal (left / upper / right) during training games
  - mean game length
Usage: python -m tools.a2_plot_training OUT.png [run ...]
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUNS = ['outputs/a2_runs/main_v3_s0', 'outputs/a2_runs/main_v3_s1', 'outputs/a2_runs/main_v3_s2']
WINDOW = 100


def load(run):
    rows = [json.loads(line) for line in open(f'{run}/duel/log.jsonl')]
    rows = [r for r in rows if 'episodes' in r and r['episodes']]
    out = {'u': np.array([r['update'] for r in rows]),
           'steps': np.array([r['env_steps'] for r in rows]) / 1e6,
           'void_n': np.array([r['invalid'] for r in rows]), 'eps': np.array([r['episodes'] for r in rows]),
           'len': np.array([r.get('mean_episode_s') or 0. for r in rows]),
           'len_w': np.array([r['episodes'] if r.get('mean_episode_s') is not None else 0 for r in rows])}
    for goal in ('left', 'upper', 'right'):
        n = np.array([r.get('by_goal', {}).get(goal, {}).get('n', 0) for r in rows], float)
        h = np.array([r.get('by_goal', {}).get(goal, {}).get('hit_rate', 0.) for r in rows]) * n
        out[goal] = (n, h)
    return out


def roll(num, den):
    k = np.ones(WINDOW)
    return np.convolve(num, k, 'valid') / np.maximum(np.convolve(den, k, 'valid'), 1e-9)


def main(png, runs):
    fig, ax = plt.subplots(1, 5, figsize=(20, 3.6))
    for i, run in enumerate(runs):
        d, c, lab = load(run), f'C{i}', f'seed {run[-1]}'
        x = d['steps'][WINDOW - 1:]
        ax[0].plot(x, roll(d['void_n'], d['eps']), c, label=lab)
        for j, goal in enumerate(('left', 'upper', 'right')):
            ax[1 + j].plot(x, roll(d[goal][1], d[goal][0]), c, label=lab)
        ax[4].plot(x, roll(d['len'] * d['len_w'], d['len_w']), c, label=lab)
    titles = ['voided games (fraction)', 'hit rate, public target LEFT', 'hit rate, public target UPPER',
              'hit rate, public target RIGHT', 'mean game length (s)']
    for a, t in zip(ax, titles):
        a.set_title(t, fontsize=10)
        a.set_xlabel('env steps (M) in the duel stage')
        a.grid(alpha=.3)
    for a in ax[:4]:
        a.set_ylim(-.02, 1.02)
    ax[0].legend(fontsize=8)
    fig.suptitle(f'A2 v3 duel-stage training games (rolling mean over {WINDOW} updates; '
                 'opponents mixed: self, own pool, league, static guard)', fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    print('wrote', png)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:] or RUNS)
