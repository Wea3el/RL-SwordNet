"""Play exported A2 policies inside the A1 side's released 30 s environment.

Integration diagnostic, not a formal comparison. The environment, referee, stop rules
and the frozen A1 policy are the A1 release's own code, unmodified, loaded through its
``peer.py``; nothing of the A2 code base is imported (the release needs the name ``sim``
for itself). The A2 policy comes from a hand-over bundle (tools/a2_export_policy.py) and
is evaluated with numpy.

Pairings
  a2a2    two continuous players (the release's kind="a2")
  mixed   the frozen A1 policy against a continuous player (kind="mixed"), A1 on each side

Adapter (the A2 side of a bout)
  observation  the release gives the continuous player its 89 public values. A2's input is
               [public 0:83, 1, 1] for an 85-input policy (the two A2 task flags of a free
               match), plus public 83:89 for a 91-input policy.
  action       the 7 increments the policy returns, clipped to [-1, 1].
  --governor env   the action goes to the environment as it is. The release integrates it
                   with a rate limit only (0.02 rad per 10 ms, hard joint limits).
  --a2-margins-deg J=DEG   with --governor a2: joint J's reference is kept DEG degrees inside its limit
                   instead of the bundle's own margin (J1 and J5: 1 degree, the others 5).
  --governor a2    A2's own reference shaping runs in the adapter first: the action is
                   reduced so that the reference stays within the bundle's tracking leash of
                   the measured joint and inside its interior joint margins, evaluated once
                   per 20 ms decision. The policy's private inputs (its last action and
                   which axes were held back) then come from the adapter, as in A2 training.
                   Uses only the robot's own joint positions and own reference.

Per bout: sides, seed, policy identities, status, stop reason, time played, score, hits
and fouls behind it, the full terminal info of the environment (terminal/*.json) and the
per-decision trace (traces/*.npz: the 89 public values given to each A2 side, joint positions
and velocities, both actions as decided and as sent, both references, score). For every environment built, physics_*.json records
what it integrates (MuJoCo version, integrator, timestep, every edit to the compiled scene
file and a digest of the live model; tools/a2_physics_fingerprint.py).

Usage (compute node; run by path so that this repository's own sim package stays out):
  python -I -B tools/a2_in_a1_env.py --release RELEASE_DIR --a2 'NAME=BUNDLE_DIR' [...]
      --pairings a2a2 mixed --bouts 2 [--seed 20261207] [--governor env a2] [--mean] --out DIR
  python -I -B tools/a2_in_a1_env.py --summarize DIR [DIR ...]      # table over bouts.jsonl of finished runs
  python -I -B tools/a2_in_a1_env.py --stops DIR [DIR ...]          # one row per stopped bout: robot, joint, contact
  python -I -B tools/a2_in_a1_env.py --compare-start TRACE.npz PHYSICS_A2_ENV.json   # adapter check at t = 0
  python -I -B tools/a2_in_a1_env.py --compare-trace TRACE.npz A2_STATES.npz         # same bout, same seed, both environments
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

SLOTS = ('a1', 'a2')
OTHER = {'a1': 'a2', 'a2': 'a1'}
SIDE = {'a1': 'left', 'a2': 'right'}
A1_NAME = 'A1 entry-25869641'


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def plain(value, depth=0):
    """JSON-safe copy of an environment info value."""
    if isinstance(value, dict):
        return {str(k): plain(v, depth+1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v, depth+1) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class Clearance:
    """--a2-clearance-cm, an optional part of A2's own reference shaping (off by default; an experiment of
    2026-12-09, not part of any trained policy). The commanded posture of a robot is kept from bringing its
    own sword nearer than the margin to its own arm or to the floor: a reference step that would do so is
    cut back, joint by joint first (the joints whose own step causes it are held), then as a whole. A step
    that does not reduce the clearance is always let through, so the robot can leave a tight posture.
    Uses the robot's own joint references and the model's geometry only; nothing about the opponent."""
    SWORD = ('shinai_blade_collision', 'shinai_guard_collision', 'adapter_plate_collision')
    LOW = ('shinai_blade_collision', 'shinai_guard_collision', 'shinai_handle_collision')

    def __init__(self, scene, margin_m):
        import mujoco
        self.mj, self.m, self.margin = mujoco, scene.model, float(margin_m)
        self.d = mujoco.MjData(self.m)
        names = {g: mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or '' for g in range(self.m.ngeom)}
        floor = [g for g, n in names.items() if n == 'floor']
        self.names, self.pairs, self.cuts = names, {}, {s: 0 for s in SLOTS}
        self.calls, self.closest = {s: 0 for s in SLOTS}, {s: 9. for s in SLOTS}   # per bout: decisions seen, smallest clearance of a commanded posture
        q = np.array(scene.data.qpos)
        for slot in SLOTS:
            own = {n[3:]: g for g, n in names.items() if n.startswith(slot+'_')}
            arm = [own[f'arm_proxy_{k}'] for k in range(1, 6) if f'arm_proxy_{k}' in own]
            sword = [g for n, g in own.items() if n.startswith(self.SWORD)]
            low = [g for n, g in own.items() if n.startswith(self.LOW)]
            pairs = [(a, b) for a in sword for b in arm]+[(a, f) for a in low for f in floor]
            # parts that are already near each other in the starting guard are neighbours by construction, not a posture to avoid
            start = self._distances(q, pairs)
            self.pairs[slot] = [pr for pr, x in zip(pairs, start) if x >= self.margin+.02]
            print(f"clearance {slot}: margin {100*self.margin:g} cm, {len(self.pairs[slot])} of {len(pairs)} part pairs watched "
                  f"(dropped as neighbours: {sorted({names[a][3:]+'/'+names[b].replace(slot+'_', '') for (a, b), x in zip(pairs, start) if x < self.margin+.02})}); "
                  f"nearest watched pair at the start {100*min([x for x in start if x >= self.margin+.02], default=float('nan')):.1f} cm", flush=True)

    def _distances(self, q, pairs):
        self.d.qpos[:] = q
        self.mj.mj_kinematics(self.m, self.d)
        return [self.mj.mj_geomDistance(self.m, self.d, a, b, .15, None) for a, b in pairs]

    def limit(self, scene, slot, ref, r):
        """The reference this decision may move to: r, or r cut back. Counts the decisions it changed."""
        q, ids, pairs = np.array(scene.data.qpos), scene.agents[slot]['qpos_ids'], self.pairs[slot]

        def clear(candidate):
            q[ids] = candidate
            return min(self._distances(q, pairs), default=1.)
        now = clear(ref)
        need = min(self.margin, now)-1e-9               # never asked to be clearer than it already is
        self.calls[slot] += 1
        self.closest[slot] = min(self.closest[slot], now)
        if clear(r) >= need:
            return r
        self.cuts[slot] += 1
        step = r-ref
        held = np.array([bool(step[j]) and clear(ref+np.where(np.arange(len(step)) == j, step, 0.)) < need for j in range(len(step))])
        for scale in (1., .5, .25):
            candidate = ref+scale*np.where(held, 0., step)
            if clear(candidate) >= need:
                return candidate
        return ref.copy()


class A2Side:
    """One exported A2 policy on one robot of the release's environment."""
    def __init__(self, name, bundle, standalone, margins_deg=None, redirect_s=None, clearance_m=None, yield_release=False):
        self.name, self.bundle = name, Path(bundle)
        self.clearance_m, self.clearance = clearance_m, None
        # --a2-yield (experiment of 2026-12-09, off by default): while the public flags (values 42 to 48) say that the
        # release's shared limit control is managing this robot's reference, the A2 player sends a zero action. The
        # release hands the reference back only after the commanded rate has matched its own within 0.02 rad/s for
        # 0.1 s (shared_limit_handoff_candidate_v3, rejoin), which a policy that samples a new action every 20 ms
        # never does; without this the reference of an A2 player stays managed (2 rad/s2) for the rest of the bout.
        self.yield_release, self.yielded = yield_release, {s: 0 for s in SLOTS}
        # --redirect: this side is the fixed 'attacker that changes direction' of m5 training (sim.a2_train.Redirect):
        # a strike policy told a new target region every redirect_s seconds; the bout stays the free match
        self.redirect = max(1, round(redirect_s/.02)) if redirect_s else None
        self.policy = standalone.A2Policy(bundle)
        self.manifest = json.loads((self.bundle/'manifest.json').read_text())
        c = self.manifest['action']
        self.lo, self.hi = np.array(c['reference_interval_rad']['low']), np.array(c['reference_interval_rad']['high'])
        self.step, self.leash = c['max_reference_step_rad_per_control_period'], c['tracking_leash_rad']
        # --a2-margins-deg: with --governor a2, keep the reference of joint J this far inside its limit
        # instead of the bundle's own margin (the release stops a bout when a measured joint reaches its limit)
        for j, deg in (margins_deg or {}).items():
            change = np.radians(deg)-c['joint_margin_rad'][j]
            self.lo[j], self.hi[j] = self.lo[j]+change, self.hi[j]-change
        if self.policy.inputs not in (83, 85, 91):
            raise SystemExit(f'{name}: {self.policy.inputs} policy inputs, no mapping from the 89 public values')

    def identity(self):
        return {'bundle': str(self.bundle), 'policy_inputs': int(self.policy.inputs),
                'policy_npz_sha256': hashlib.sha256((self.bundle/'policy.npz').read_bytes()).hexdigest(),
                'source_checkpoint': self.manifest.get('source_checkpoint'), 'code': self.manifest.get('code', {}).get('git_commit')}

    def start(self, seed=0):
        # per robot: one policy may play both sides of a bout
        self.memory = {s: (np.zeros(7), np.zeros(7)) for s in SLOTS}
        self.told = {s: [0, None, np.random.default_rng([seed, 77, i])] for i, s in enumerate(SLOTS)}
        self.yielded = {s: 0 for s in SLOTS}
        if self.clearance is not None:
            c = self.clearance
            c.cuts, c.calls, c.closest = {s: 0 for s in SLOTS}, {s: 0 for s in SLOTS}, {s: 9. for s in SLOTS}

    def act(self, public, physics, slot, rng, governor):
        public = np.asarray(public, np.float64)
        if public.shape != (89,):
            raise ValueError(f'expected the 89 public values, got {public.shape}')
        x = public[:83].copy()
        if governor == 'a2':                         # A2's private control state, kept by the adapter
            x[35:42], x[42:49] = self.memory[slot]
        if self.redirect:
            t = self.told[slot]
            if t[0] % self.redirect == 0:            # a new region, never the same twice in a row
                t[1] = int(t[2].integers(3)) if t[1] is None else int((t[1]+1+t[2].integers(2)) % 3)
            t[0] += 1
            x[73:76] = 0.
            x[73+t[1]] = 1.
        if self.policy.inputs >= 85:
            x = np.concatenate([x, [1., 1.]])        # both sides can score in a free match
        if self.policy.inputs == 91:
            x = np.concatenate([x, public[83:89]])
        decided = np.clip(self.policy.action(x, rng), -1., 1.).astype(float)
        sent = decided
        if governor == 'a2':
            q = np.asarray(physics.scene.data.qpos[physics.scene.agents[slot]['qpos_ids']], float)
            ref = np.asarray(physics.q_ref[slot], float)
            r, held = ref.copy(), np.zeros(7, bool)
            for _ in range(2):                       # the two 10 ms control periods of this decision
                desired = r+decided*self.step
                low = np.maximum.reduce((self.lo, r-self.step, np.minimum(r, q-self.leash)))
                high = np.minimum.reduce((self.hi, r+self.step, np.maximum(r, q+self.leash)))
                held |= (desired < low) | (desired > high)
                r = np.clip(desired, low, high)
            if self.clearance_m:                     # --a2-clearance-cm: sword kept clear of the own arm and the floor
                if self.clearance is None:
                    self.clearance = Clearance(physics.scene, self.clearance_m)
                r = self.clearance.limit(physics.scene, slot, ref, r)
            sent = np.clip((r-ref)/(2*self.step), -1., 1.)
            if self.yield_release and public[42:49].any():      # the release is managing this reference: ask for no motion
                sent, held = np.zeros(7), np.ones(7, bool)
                self.yielded[slot] += 1
            self.memory[slot] = (decided, held.astype(float))
        return decided, sent


def play(env, sides, a1_policy, seed, sampled, governor, torch):
    """One bout. sides[slot] is an A2Side or 'a1'. Returns (record, terminal info, trace)."""
    obs = env.reset()
    physics = env.physics
    rngs = {s: np.random.default_rng([seed, i]) for i, s in enumerate(SLOTS)}
    gens = {s: torch.Generator().manual_seed(seed*2+i) for i, s in enumerate(SLOTS)} if torch else {}
    for side in sides.values():
        if side != 'a1':
            side.start(seed)
    trace = {k: [] for k in ('public', 'qpos', 'qvel', 'decided', 'sent', 'a1_action', 'q_ref', 'score', 'match_time_s')}
    events, unresolved, suppressed, a1_choices = [], 0, 0, {s: 0 for s in SLOTS}
    info, done, steps = {'status': 'not_started'}, False, 0
    while not done and steps < 1501:
        actions, decided, sent, a1_act = {}, np.zeros((2, 7)), np.zeros((2, 7)), [-1, -1]
        # the 89 public values each continuous player was given for this decision (NaN on an A1 side)
        trace['public'].append(np.stack([np.full(89, np.nan) if sides[s] == 'a1' else np.asarray(obs[s], float) for s in SLOTS]))
        for i, s in enumerate(SLOTS):                # both read the same pre-step observations
            if sides[s] == 'a1':
                d = a1_policy.act(obs[s], generator=gens[s], deterministic=not sampled)
                actions[s], a1_act[i] = d.action, int(d.action)
                a1_choices[s] += int(d.action != 0)
            else:
                decided[i], sent[i] = sides[s].act(obs[s], physics, s, rngs[s] if sampled else None, governor)
                actions[s] = sent[i].copy()
        obs, _, done, info = env.step(actions)
        steps += 1
        events += [dict(e, source=None) for e in info.get('timed_events', [])]
        unresolved += len(info.get('unresolved_contact_events', []))
        suppressed += len(info.get('timed_suppressed_hits', []))
        score = info.get('score') or info.get('score_at_invalid_stop') or {}
        trace['qpos'].append(np.array(physics.scene.data.qpos)); trace['qvel'].append(np.array(physics.scene.data.qvel))
        trace['decided'].append(decided); trace['sent'].append(sent); trace['a1_action'].append(a1_act)
        trace['q_ref'].append(np.stack([np.asarray(physics.q_ref[s], float) for s in SLOTS]))
        trace['score'].append([score.get('a1', -1), score.get('a2', -1)])
        trace['match_time_s'].append(info.get('match_time_s', np.nan))
    score = info.get('score') or info.get('score_at_invalid_stop')
    completed = bool(done and info.get('status') == 'timed_complete' and not info.get('invalid'))
    names = {s: A1_NAME if sides[s] == 'a1' else sides[s].name for s in SLOTS}
    count = lambda kind, s: sum(e.get('kind') == kind and s in e.get('credited_slots', []) for e in events)
    isolation = info.get('round_isolation') if isinstance(info.get('round_isolation'), dict) else {}
    record = {
        'left': names['a1'], 'right': names['a2'], 'seed': seed, 'actions': 'sampled' if sampled else 'mean',
        'a2_governor': governor, 'status': 'completed_30s' if completed else str(info.get('status')),
        'completed_30s': completed, 'decisions': steps, 'played_s': info.get('match_time_s'),
        'score': None if score is None else {SIDE[s]: score[s] for s in SLOTS},
        'winner': SIDE.get(info.get('winner')) if completed else None,
        'hits': {SIDE[s]: count('target_hit', s) for s in SLOTS},
        # a foul event credits the opponent of the robot that fouled
        'fouls_by': {SIDE[s]: count('foul', OTHER[s]) for s in SLOTS},
        'unattributed_contacts': unresolved, 'ticks_with_suppressed_hits': suppressed,
        'stop': None if completed else {
            'fault': info.get('fault'), 'interruption_reason': info.get('interruption_reason'),
            'original_faults': info.get('original_faults'), 'learning_mode': info.get('learning_mode'),
            'round_isolation': {k: isolation.get(k) for k in ('classification', 'disposition', 'reason') if k in isolation}},
        'a1_non_wait_decisions': {SIDE[s]: a1_choices[s] for s in SLOTS if sides[s] == 'a1'},
        'events': [{'kind': e.get('kind'), 'match_time_s': None, 'tick': e.get('tick'),
                    'point_to': [SIDE[s] for s in e.get('credited_slots', [])]} for e in events]}
    return plain(record), plain(info), {k: np.array(v) for k, v in trace.items()}


def summarize(dirs):
    """Per pairing and A2 governor, over both side assignments: how the bouts ended and what was scored.
    Points, hits and fouls are written [first-named, second-named]."""
    rows = [json.loads(line) for d in dirs for line in (Path(d)/'bouts.jsonl').read_text().splitlines() if line.strip()]
    out = {}
    for r in rows:
        x, y = sorted([r['left'], r['right']], key=lambda n: (n != A1_NAME, n))
        g = out.setdefault(f"{x} vs {y} | A2 governor: {r['a2_governor']}", {
            'order': [x, y], 'a2_governor': r['a2_governor'], 'bouts': 0, 'completed_30s': 0, 'stopped': 0, 'errors': 0,
            'played_s': [], 'stop_reasons': {}, 'points': [0, 0], 'hits': [0, 0], 'fouls_by': [0, 0],
            'unattributed_contacts': 0, 'wins': [0, 0], 'draws': 0, 'seeds': []})
        g['bouts'] += 1
        g['seeds'] = sorted(set(g['seeds']+[r['seed']]))
        if r['status'] == 'adapter_or_environment_error':
            g['errors'] += 1
            g['stop_reasons'][r['error'][:80]] = g['stop_reasons'].get(r['error'][:80], 0)+1
            continue
        side = {r['left']: 'left', r['right']: 'right'}
        if r['left'] == r['right']:
            side = {x: 'left'}
        sx, sy = side[x], 'right' if side[x] == 'left' else 'left'
        g['played_s'].append(r['played_s'])
        for key in ('hits', 'fouls_by'):
            g[key][0] += r[key][sx]; g[key][1] += r[key][sy]
        if r.get('score'):
            g['points'][0] += r['score'][sx]; g['points'][1] += r['score'][sy]
        g['unattributed_contacts'] += r['unattributed_contacts']
        if r['completed_30s']:
            g['completed_30s'] += 1
            if r['winner'] is None:
                g['draws'] += 1
            else:
                g['wins'][0 if r['winner'] == sx else 1] += 1
        else:
            g['stopped'] += 1
            stop = r.get('stop') or {}
            faults = stop.get('original_faults') or stop.get('fault') or [r['status']]
            # which robot a joint-limit stop names is recorded per bout; here only the kind of stop
            kinds = sorted({str(f).split(':')[0] for f in faults})
            reason = f"{r['status']}: {' + '.join(kinds)}"
            g['stop_reasons'][reason] = g['stop_reasons'].get(reason, 0)+1
    for g in out.values():
        t = g.pop('played_s')
        g['played_s_mean'], g['played_s_min'], g['played_s_max'] = (
            (round(float(np.mean(t)), 2), round(float(np.min(t)), 2), round(float(np.max(t)), 2)) if t else (None, None, None))
    return out


def stops(dirs):
    """One row per bout that did not reach 30 s: what the release's stop names, with the policy on that
    side in place of the slot. Returns (header, rows) for a tab-separated table."""
    rows = [json.loads(line) for d in dirs for line in (Path(d)/'bouts.jsonl').read_text().splitlines() if line.strip()]
    out = []
    for r in rows:
        if r['completed_30s'] or r['status'] == 'adapter_or_environment_error':
            continue
        who = {'a1': f"left ({r['left']})", 'a2': f"right ({r['right']})"}
        stop = r.get('stop') or {}
        cls = (stop.get('round_isolation') or {}).get('classification') or {}
        faults = stop.get('original_faults') or cls.get('original_faults') or stop.get('fault') or []
        robots = sorted({who[f.split(':')[1][:2]] for f in faults if ':' in f and f.split(':')[1][:2] in who})
        joints = sorted({j.split('_')[1] for f in faults if 'assistance:' in f for j in f.split(':')[1].split(',')})
        depth = cls.get('maximum_native_penetration_m') or 0.
        out.append([r['left'], r['right'], r['a2_governor'], r['seed'], round(r['played_s'], 2),
                    f"{r['score']['left']}:{r['score']['right']}" if r.get('score') else '',
                    ' + '.join(sorted({f.split(':')[0] for f in faults})), '; '.join(robots), ' '.join(joints),
                    '; '.join(c.replace('a1:', 'left ').replace('a2:', 'right ').replace('world:', '') for c in cls.get('contact_categories') or []),
                    round(1000*depth, 2) if depth else '', cls.get('disposition', '')])
    return ['left', 'right', 'a2_governor', 'seed', 'played_s', 'score_at_stop', 'stop', 'robot_named', 'joint_named',
            'contacts_at_stop', 'deepest_contact_mm', 'training_disposition'], out


def compare_start(trace_npz, a2_physics_json, contact='a1c'):
    """Adapter check: the 89 public values the release gives each continuous player at the first
    decision of a bout, against what A2's own environment gives at the start of a match
    (tools/a2_physics_fingerprint.py, same contact setting). Both robots are at rest in the guard."""
    given = np.load(trace_npz)['public'][0]
    own = json.loads(Path(a2_physics_json).read_text())[contact]['reset_public_observation']
    names = [(0, 14, 'own joints'), (14, 28, 'opponent joints'), (28, 49, 'own control state'), (49, 73, 'grip and tip'),
             (73, 76, 'target flags'), (76, 77, 'remaining time'), (77, 83, 'blade clearances'), (83, 89, 'match values')]
    out = {}
    for i, slot in enumerate(SLOTS):
        if np.isnan(given[i]).all():
            continue
        diff = np.abs(given[i]-np.array(own[slot]))
        out[slot] = {'max_abs_difference': float(diff.max()),
                     'by_group': {n: float(diff[a:b].max()) for a, b, n in names},
                     'entries_over_1e-3': [(int(k), float(given[i][k]), float(own[slot][k])) for k in np.flatnonzero(diff > 1e-3)]}
    return out


def compare_trace(trace_npz, a2_states_npz):
    """The same bout in both environments: same policies, same seed, so the same action noise. The physics
    and the start state are the same, so the two traces agree for as long as a command becomes the same joint
    reference in both. Reports, per quantity, the first decision at which they differ and by how much.
    trace_npz: this runner's trace. a2_states_npz: sim.a2_match --states of A2's own environment."""
    a, b = np.load(trace_npz), np.load(a2_states_npz)
    n = min(len(a['qpos']), len(b['qpos']))
    pairs = {'policy action (clipped, before any governor)': (a['decided'][:n], np.clip(b['action'][:n], -1., 1.), 1e-4),
             'joint reference [rad]': (a['q_ref'][:n], b['q_ref'][:n], 1e-6),
             'joint position [rad]': (a['qpos'][:n].reshape(n, 2, 7), b['qpos'][:n].reshape(n, 2, 7), 1e-6)}
    out = {'decisions_in_a1_environment': int(len(a['qpos'])), 'decisions_in_a2_environment': int(len(b['qpos'])),
           'score_at_end_a1_environment': a['score'][-1].tolist(), 'score_at_end_a2_environment': b['score'][-1].tolist()}
    for name, (x, y, tol) in pairs.items():
        d = np.abs(x-y).reshape(n, -1).max(1)
        first = int(np.argmax(d > tol)) if (d > tol).any() else None
        entry = {'tolerance': tol, 'first_decision_that_differs': first,
                 'time_s': None if first is None else round(.02*first, 2),
                 'max_difference_before_it': float(d[:first].max()) if first else (float(d.max()) if first is None else 0.),
                 'max_difference_overall': float(d.max())}
        if first is not None:
            k = np.unravel_index(np.argmax(np.abs(x[first]-y[first])), x[first].shape)
            entry['largest_at_that_decision'] = {'robot': ['left', 'right'][int(k[0])], 'joint': f'J{int(k[1])}',
                                                 'a1_environment': float(x[first][k]), 'a2_environment': float(y[first][k])}
        out[name] = entry
    return out


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--compare-trace':
        print(json.dumps(compare_trace(sys.argv[2], sys.argv[3]), indent=1))
        return
    if len(sys.argv) == 4 and sys.argv[1] == '--compare-start':
        print(json.dumps(compare_start(sys.argv[2], sys.argv[3]), indent=1))
        return
    if len(sys.argv) > 2 and sys.argv[1] == '--stops':
        header, rows = stops(sys.argv[2:])
        print('\n'.join('\t'.join(str(v) for v in row) for row in [header]+rows))
        return
    if len(sys.argv) > 2 and sys.argv[1] == '--summarize':
        summary = summarize(sys.argv[2:])
        for name, g in summary.items():
            print(f"{name}: bouts {g['bouts']}, 30 s completed {g['completed_30s']}, stopped {g['stopped']}, errors {g['errors']}, "
                  f"played {g['played_s_mean']} s ({g['played_s_min']}-{g['played_s_max']}), points {g['points']}, hits {g['hits']}, "
                  f"fouls by {g['fouls_by']}, unattributed {g['unattributed_contacts']}, {g['stop_reasons']}")
        print(json.dumps(summary, indent=1))
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--release', required=True, help='the A1 release folder (scene restored with its prepare-scene)')
    p.add_argument('--a2', nargs='+', required=True, help='NAME=BUNDLE_DIR of an exported A2 policy')
    p.add_argument('--pairings', nargs='+', default=['a2a2', 'mixed'], choices=['a2a2', 'mixed'])
    p.add_argument('--bouts', type=int, default=2, help='per side assignment of a pairing')
    p.add_argument('--seed', type=int, default=20261207)
    p.add_argument('--governor', nargs='+', default=['env'], choices=['env', 'a2'])
    p.add_argument('--a2-margins-deg', nargs='*', default=[], metavar='J=DEG',
                   help="with --governor a2: keep joint J's reference DEG degrees inside its limit instead of the "
                        "bundle's margin, e.g. 5=5 (J5: 5 degrees instead of 1)")
    p.add_argument('--a2-clearance-cm', type=float, default=None,
                   help="with --governor a2: also keep the commanded posture's sword this far from the robot's own arm "
                        "and from the floor (class Clearance; off by default)")
    p.add_argument('--a2-yield', action='store_true',
                   help="with --governor a2: send a zero action while the release's shared limit control manages the "
                        "robot's reference (public flags 42 to 48), so that it can hand the reference back")
    p.add_argument('--mean', action='store_true', help='mean actions on both sides instead of sampled')
    p.add_argument('--self-play', action='store_true', help='a2a2: also each A2 policy against itself')
    p.add_argument('--redirect', nargs=2, default=None, metavar=('NAME_PART', 'SECONDS'),
                   help='an A2 policy whose NAME contains NAME_PART is told a new target region every SECONDS '
                        '(the direction-changing fixed opponent of m5)')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    root, out = Path(a.release).resolve(), Path(a.out).resolve()
    (out/'traces').mkdir(parents=True, exist_ok=True); (out/'terminal').mkdir(exist_ok=True)
    here = Path(__file__).resolve().parent
    standalone = load_module(here/'a2_policy_standalone.py', 'a2_policy_standalone')
    physics_fp = load_module(here/'a2_physics_fingerprint.py', 'a2_physics_fingerprint')
    digests = {}

    def record_physics(env, label):
        """What the environment integrates: MuJoCo version, options, edits to the scene file."""
        f = physics_fp.fingerprint(env.physics.scene.model, root/'scene'/'scene.mjb')
        f['controller'] = plain(physics_fp.controller(env.physics))
        if label in digests and digests[label] != f['live_model_digest']:
            raise SystemExit(f'physics of {label} changed during the run')
        digests[label] = f['live_model_digest']
        (out/f'physics_{label}.json').write_text(json.dumps(plain(f), indent=1))
        edits = {k: [(g['live_value'], g['count']) for g in v.get('geoms', [])] for k, v in f['arrays_changed_from_scene_file'].items()}
        print(f"physics {label}: MuJoCo {f['mujoco_version']}, {f['integrator']}, {f['timestep_s']} s, scene {f['scene_mjb_sha256'][:12]}, "
              f"live model {f['live_model_digest'][:16]}, edits to the scene file {edits} {f['options_changed_from_scene_file']}", flush=True)
    margins = {int(j): float(deg) for j, deg in (x.split('=') for x in a.a2_margins_deg)}
    margin_tag = ''.join(f'-J{j}m{deg:g}' for j, deg in sorted(margins.items()))
    if a.a2_clearance_cm:
        margin_tag += f'-clear{a.a2_clearance_cm:g}cm'
    if a.a2_yield:
        margin_tag += '-yield'
    a2 = [A2Side(n, b, standalone, margins, float(a.redirect[1]) if a.redirect and a.redirect[0] in n else None,
                 a.a2_clearance_cm/100 if a.a2_clearance_cm else None, a.a2_yield)
          for n, b in (x.split('=', 1) for x in a.a2)]
    peer = load_module(root/'peer.py', 'a1_release_peer')
    receipt = peer.verify_release(root)
    started = time.time()

    a1_policy, a1_proof, torch = None, None, None
    if 'mixed' in a.pairings:
        # the release's own loader: exact two-A1 environment, verified identity, frozen weights
        env = peer.make_graph_env(root)
        env.reset()
        a1_policy, a1_proof = peer.load_policy(env, root)
        record_physics(env, 'graph_a1_vs_a1')         # the exact environment the A1 policy was verified in
        env.close()
        import torch
        torch.set_num_threads(1)
        print(f'A1 policy loaded and verified ({time.time()-started:.0f} s)', flush=True)
    peer._activate_runtime(root)
    from sim.a1_isolation_candidate import make_graph_env as factory

    plans = []                                       # (kind, graph_slot, {slot: side})
    if 'a2a2' in a.pairings:
        for i, x in enumerate(a2):
            for j, y in enumerate(a2):
                if i != j or a.self_play:
                    plans.append(('a2', 'a1', {'a1': x, 'a2': y}))
    if 'mixed' in a.pairings:
        for x in a2:
            plans += [('mixed', 'a1', {'a1': 'a1', 'a2': x}), ('mixed', 'a2', {'a1': x, 'a2': 'a1'})]
    meta = {'purpose': 'integration diagnostic: A2 policies inside the A1 release environment; not a formal comparison',
            'release': str(root), 'release_receipt': plain(receipt), 'a1_policy': A1_NAME,
            'a1_policy_proof': plain({k: a1_proof[k] for k in ('completed_updates', 'completed_episodes', 'loader_version')
                                      if a1_proof and k in a1_proof}),
            'a2_policies': {s.name: s.identity() for s in a2}, 'a2_margins_deg_with_governor_a2': margins, 'a2_clearance_cm_with_governor_a2': a.a2_clearance_cm, 'a2_yield_with_governor_a2': a.a2_yield, 'first_seed': a.seed, 'redirect': a.redirect, 'bouts_per_side_assignment': a.bouts,
            'adapter': 'tools/a2_in_a1_env.py', 'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'meta.json').write_text(json.dumps(meta, indent=1))
    log = (out/'bouts.jsonl').open('a')
    envs = {}
    for kind, graph_slot, sides in plans:
        key = (kind, graph_slot)
        for governor in a.governor:
            for k in range(a.bouts):
                seed = a.seed+k
                names = [A1_NAME if sides[s] == 'a1' else sides[s].name for s in SLOTS]
                tag = (f"{kind}_{'_vs_'.join(n.replace(' ', '-') for n in names)}_gov-{governor}"
                       f"{margin_tag if governor == 'a2' else ''}_seed{seed}")
                t0 = time.time()
                try:
                    if key not in envs:
                        envs[key] = factory(root/'scene', kind=kind, graph_slot=graph_slot)
                        print(f'environment kind={kind} graph_slot={graph_slot} built ({time.time()-t0:.0f} s)', flush=True)
                        envs[key].reset()
                        record_physics(envs[key], f'{kind}_graph-{graph_slot}' if kind == 'mixed' else kind)
                    record, info, trace = play(envs[key], sides, a1_policy, seed, not a.mean, governor, torch)
                    if governor == 'a2' and margins:
                        record['a2_margins_deg'] = {f'J{j}': deg for j, deg in sorted(margins.items())}
                    if governor == 'a2' and a.a2_yield:
                        record['a2_yield_decisions'] = {SIDE[s]: sides[s].yielded[s] for s in SLOTS if sides[s] != 'a1'}
                    limit = (info.get('shared_limit_control') or {}).get('slots') if isinstance(info, dict) else None
                    if limit:                                # the release's own counters of its shared limit control
                        record['release_limit_control'] = {SIDE[s]: {k: limit[s].get(k) for k in ('control_calls', 'active_calls', 'activations')}
                                                           for s in SLOTS if s in limit}
                    if governor == 'a2' and a.a2_clearance_cm:
                        record['a2_clearance_cm'] = a.a2_clearance_cm
                        mine = [s for s in SLOTS if sides[s] != 'a1' and sides[s].clearance is not None]
                        record['a2_clearance_cut_decisions'] = {SIDE[s]: sides[s].clearance.cuts[s] for s in mine}
                        record['a2_clearance_checked_decisions'] = {SIDE[s]: sides[s].clearance.calls[s] for s in mine}
                        record['a2_clearance_closest_commanded_cm'] = {SIDE[s]: round(100*sides[s].clearance.closest[s], 2) for s in mine}
                    (out/'terminal'/f'{tag}.json').write_text(json.dumps(info, indent=1))
                    np.savez_compressed(out/'traces'/f'{tag}.npz', decision_s=.02, slots=np.array(SLOTS), **trace)
                except Exception as exc:              # keep the failure, rebuild the environment for the next bout
                    record = {'left': names[0], 'right': names[1], 'seed': seed, 'a2_governor': governor,
                              'status': 'adapter_or_environment_error', 'completed_30s': False,
                              'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()[-3000:]}
                    env = envs.pop(key, None)
                    try:
                        env and env.close()
                    except Exception:
                        pass
                record.update(kind=kind, tag=tag, wall_s=round(time.time()-t0, 1))
                log.write(json.dumps(record)+'\n'); log.flush()
                stop = record.get('stop') or {}
                print(f"{record['left']} | {record['right']} | {kind} gov={governor} seed={seed}: {record['status']} "
                      f"played {record.get('played_s')} s score {record.get('score')} hits {record.get('hits')} "
                      f"fouls {record.get('fouls_by')} {stop.get('fault') or stop.get('original_faults') or record.get('error', '')}",
                      flush=True)
    for (kind, graph_slot), env in envs.items():       # the same physics at the end as at the start
        record_physics(env, f'{kind}_graph-{graph_slot}' if kind == 'mixed' else kind)
        env.close()
    if peer.verify_release(root) != receipt:
        raise SystemExit('the release changed during the run')
    print(f'done ({time.time()-started:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
