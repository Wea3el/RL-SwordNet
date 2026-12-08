"""How many points can one attack path score in a 30 s match by going in and out?

Rule check, not a policy: the match re-arms a blade once it has been more than 2 mm outside
every active region for 20 ms (a2_env.REARM_CLEAR_M / REARM_TICKS). A frozen A2 policy
attacks the static common guard until its first hit; from then on a script replays the
policy's own accepted joint references backwards until the blade may score again, then
forwards until it scores, and so on, through the same governor and physics. The count is
a lower bound on what repeated shallow re-entries are worth against a defender that
does not move. Uses no A1 data.

Usage: python tools/a2_match_farm_probe.py CKPT [--contact c2] [--seconds 30] [--out probe.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.a2_env import A2Config, A2Duel, contact_solref  # noqa: E402
from sim.a2_train import Policy  # noqa: E402

SCENE = str(Path(__file__).resolve().parents[1]/'outputs/a2_scene')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('ckpt')
    p.add_argument('--contact', default='shared')
    p.add_argument('--seconds', type=float, default=30.)
    p.add_argument('--out')
    a = p.parse_args()
    snap = torch.load(a.ckpt, weights_only=False)
    policy, rng = Policy(snap['actor'], snap['norm']), np.random.default_rng(0)
    env = A2Duel(SCENE, A2Config(episode_s=a.seconds, match=True, blade_contact_solref=contact_solref(a.contact)))
    obs, done, zero = env.reset(), False, np.zeros(7, np.float32)
    step = 2*env.cfg.max_reference_speed_rad_s*.01          # largest reference change per 20 ms decision
    path, k, direction, info = [env.q_ref['a1'].copy()], 0, 0, {'status': 'ongoing'}
    while not done:
        if direction == 0:                                  # the policy's own first attack
            act = policy.act(obs['a1'], rng, True)[0]
        else:
            k = int(np.clip(k+direction, 0, len(path)-1))
            act = np.clip((path[k]-env.q_ref['a1'])/step, -1, 1)
        before = env.score['a1']
        obs, _, done, info = env.step({'a1': act, 'a2': zero})
        if done:
            break
        if direction == 0:
            path.append(env.q_ref['a1'].copy())
            k = len(path)-1
        if env.score['a1'] > before or (direction > 0 and k == len(path)-1 and not env.can_score('a1')):
            direction = -1                                  # scored (or already inside): back out
        elif direction < 0 and env.can_score('a1'):
            direction = 1                                   # armed again: back in
    hits = [e['tick']/1000 for e in env.events if e['kind'] == 'hit' and e['by'] == 'a1']
    gaps = np.diff(hits)
    row = {'ckpt': a.ckpt, 'physics': env.physics_version, 'bout_s': a.seconds, 'status': info['status'],
           'fault': info.get('fault'), 'played_s': info['tick']/1000, 'score': dict(env.score),
           'first_hit_s': hits[0] if hits else None, 'points_from_repeats': max(0, len(hits)-1),
           'seconds_between_repeat_hits_median': float(np.median(gaps)) if len(gaps) else None,
           'fouls': [e for e in env.events if e['kind'] == 'foul'][:5]}
    print(json.dumps(row, indent=1, default=str))
    if a.out:
        Path(a.out).write_text(json.dumps({**row, 'hit_times_s': hits}, indent=1, default=str))


if __name__ == '__main__':
    main()
