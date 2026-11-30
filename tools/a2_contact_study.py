"""Diagnostic (no rule change): how stiff must blade contact be for fast clashes
to stay under the shared 5 mm proxy-penetration limit?

Each variant edits only the blade collision geoms of a loaded copy of the shared
scene (geom solref/solimp); blade-blade contacts get exactly the variant value,
blade-vs-other contacts get MuJoCo's solmix average. Replays clash-prone
matchups (cross-seed duel finals, strike vs strike) and logs per game: outcome,
fault, peak blade-blade depth, closing speed at onset, peak blade normal force,
MuJoCo warnings and simulation speed. Also re-runs the A1 attack replay and a
zero-action guard hold under each variant as sanity checks.
Usage: python -m tools.a2_contact_study OUT.json [workers] [games_per_matchup] [study: v1|v2]
"""
import json
import multiprocessing as mp
import sys
import time

import mujoco
import numpy as np
import torch

STUDIES = {
    'v1': {'baseline_tc20ms': {}, 'blade_tc5ms': {'solref': (.005, 1.)}, 'blade_tc3ms': {'solref': (.003, 1.)},
           'blade_tc2ms': {'solref': (.002, 1.)}, 'blade_imp_0.99': {'solimp': (.99, .999, .001, .5, 2.)}},
    # v2: also stiffen the sword guards (tsuba); blade-on-guard is a legal neutral contact too
    'v2': {'bladeguard_tc3ms': {'solref': (.003, 1.), 'guard': True},
           'bladeguard_tc2.5ms': {'solref': (.0025, 1.), 'guard': True}},
}
ALL_VARIANTS = {k: v for study in STUDIES.values() for k, v in study.items()}   # workers look up here
VARIANTS = dict(STUDIES['v1'])                                                    # the study being run
R = 'outputs/a2_runs'
SNAP = {'v2s0': f'{R}/main_v2_s0/duel/pool/u02620.pt', 'v2s1': f'{R}/main_v2_s1/duel/pool/u01890.pt',
        'v2s2': f'{R}/main_v2_s2/duel/pool/u02720.pt',
        'v2s0_strike': f'{R}/main_v2_s0/strike/latest.pt', 'v2s1_strike': f'{R}/main_v2_s1/strike/latest.pt',
        'v1s0_strike': f'{R}/main_s0/strike/latest.pt', 'v1s1_strike': f'{R}/main_s1/strike/latest.pt'}
MATCHUPS = [('v2s0', 'v2s1'), ('v2s1', 'v2s0'), ('v2s0', 'v2s2'), ('v2s2', 'v2s0'), ('v2s1', 'v2s2'), ('v2s2', 'v2s1'),
            ('v2s0_strike', 'v2s1_strike'), ('v1s0_strike', 'v1s1_strike')]
_W = {}


def _env():
    if 'env' not in _W:
        from sim.a2_env import A2Config, A2Duel
        env = A2Duel('outputs/a2_scene', A2Config(episode_s=10.))
        _register(env)
        _W['env'] = env
    return _W['env']


def _register(env):
    if 'ids' in _W:
        return
    m = env.scene.model
    owner = {}
    for s in ('a1', 'a2'):
        for g in env.blade_ids[s]:
            owner[int(g)] = s
        owner[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_shinai_guard_collision')] = s
    ids = np.array(sorted(owner))
    blades = np.concatenate([env.blade_ids[s] for s in ('a1', 'a2')])
    _W.update(ids=ids, blades=blades, owner=owner, solref=m.geom_solref[ids].copy(), solimp=m.geom_solimp[ids].copy())


def apply(env, variant):
    m, ids = env.scene.model, _W['ids']
    m.geom_solref[ids] = _W['solref']
    m.geom_solimp[ids] = _W['solimp']
    v = ALL_VARIANTS[variant]
    if not v.get('guard'):
        ids = _W['blades']
    if 'solref' in v:
        m.geom_solref[ids] = v['solref']
    if 'solimp' in v:
        m.geom_solimp[ids] = v['solimp']


def _policy(name):
    from sim.a2_train import Policy
    key = 'pol:'+name
    if key not in _W:
        s = torch.load(SNAP[name], weights_only=False)
        _W[key] = Policy(s['actor'], s['norm'])
    return _W[key]


def game(task):
    variant, a, b, k = task
    torch.set_num_threads(1)
    from sim.a2_env import SLOTS
    env = _env()
    apply(env, variant)
    m, d = env.scene.model, env.scene.data
    owner = _W['owner']
    f6, vel = np.zeros(6), np.zeros(6)
    st = {'peak_bb_mm': 0., 'peak_any_mm': 0., 'peak_any_pair': None, 'onset_closing_m_s': [], 'peak_bb_fn': 0.,
          'bb_ticks': 0, 'warnings': 0}
    prev_bb = [False]
    orig = type(env)._faults

    def hook(self):
        if d.ncon:
            depth = -d.contact.dist[:d.ncon]
            i = int(np.argmax(depth))
            if depth[i]*1e3 > st['peak_any_mm']:
                st['peak_any_mm'] = float(depth[i]*1e3)
                st['peak_any_pair'] = f'{m.geom(int(d.contact.geom1[i])).name}|{m.geom(int(d.contact.geom2[i])).name}'
        bb = False
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in owner and c.geom2 in owner and owner[c.geom1] != owner[c.geom2]:
                bb = True
                st['peak_bb_mm'] = max(st['peak_bb_mm'], float(-c.dist*1e3))
                mujoco.mj_contactForce(m, d, i, f6)
                st['peak_bb_fn'] = max(st['peak_bb_fn'], float(f6[0]))
                if not prev_bb[0]:
                    rel = np.zeros(3)
                    for sign, g in ((1, c.geom1), (-1, c.geom2)):
                        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g, vel, 0)
                        rel += sign*(vel[3:]+np.cross(vel[:3], c.pos-d.geom_xpos[g]))
                    st['onset_closing_m_s'].append(round(float(abs(rel@c.frame[:3])), 3))
        st['bb_ticks'] += bb
        prev_bb[0] = bb
        st['warnings'] += int(d.warning.number.sum())
        return orig(self)

    env._faults = hook.__get__(env)
    rng = {s: np.random.default_rng([k, i]) for i, s in enumerate(SLOTS)}
    pol = {'a1': _policy(a), 'a2': _policy(b)}
    t0 = time.time()
    obs, done = env.reset(None), False
    while not done:
        acts = {s: pol[s].act(obs[s], rng[s], k == 0)[0] for s in SLOTS}
        obs, _, done, info = env.step(acts)
    del env._faults
    st['onset_closing_m_s'] = st['onset_closing_m_s'][:6]
    return {'variant': variant, 'a1': a, 'a2': b, 'k': k, 'deterministic': k == 0, 'status': info['status'],
            'winner': info.get('winner'), 'fault': info.get('fault'), 'fouls': info.get('fouls'),
            'entries': info.get('entries', [])[:2], 'sim_s': info['tick']/1000,
            'wall_per_sim_s': (time.time()-t0)/max(info['tick']/1000, 1e-3), **st}


def sanity(variant):
    import sim.a2_eval as ev
    from sim.a2_env import A2Duel, SLOTS
    orig_init = A2Duel.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        _register(self)
        apply(self, variant)
    A2Duel.__init__ = init
    try:
        rows = ev.replay_a1('outputs/a2_scene', 10., .1)
    finally:
        A2Duel.__init__ = orig_init
    env = _env()
    apply(env, variant)
    env.reset(None)
    for _ in range(100):                       # 2 s zero action: must hold the guard with no contact
        _, _, done, info = env.step({s: np.zeros(7) for s in SLOTS})
    hold = {'status': info['status'], 'ncon': int(env.scene.data.ncon),
            'max_q_dev_rad': float(max(np.abs(env.scene.data.qpos[env.scene.agents[s]['qpos_ids']]-env.guard).max()
                                       for s in SLOTS))}
    return {'variant': variant, 'a1_replay': [(r['attack'], r['slot'], r['outcome'], r['time_s'], r['fault'])
                                              for r in rows], 'guard_hold': hold}


if __name__ == '__main__':
    out = sys.argv[1]
    if len(sys.argv) > 4:
        VARIANTS.clear()
        VARIANTS.update(STUDIES[sys.argv[4]])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    tasks = [(v, a, b, k) for v in VARIANTS for a, b in MATCHUPS for k in range(games)]
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=None) as pool:
        san = pool.map_async(sanity, list(VARIANTS), chunksize=1)
        rows = pool.map(game, tasks, chunksize=1)
        sanity_rows = san.get()
    json.dump({'variants': VARIANTS, 'matchups': MATCHUPS, 'snapshots': SNAP, 'games': rows, 'sanity': sanity_rows},
              open(out, 'w'), indent=1, default=str)
    print('wrote', out, len(rows), 'games')
