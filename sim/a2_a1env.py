"""A2's training interface over the A1 release's environment (``a2_train --env a1release``).

``A1ReleaseDuel`` offers the part of ``A2Duel`` that the trainer's worker uses, for the free
30 s match only, and plays every step inside the A1 side's released environment with two
continuous players (the release's kind="a2"). The release runs in its own process
(tools/a2_a1env_server.py), unmodified: its command path (rate limit and shared reference
filter), referee, overlap rule and stop rules decide everything. Nothing of A2's own
environment is used. Without ``governor`` the actions are sent as they are.

``governor`` (a2_train --a2-governor): the A2 player is the policy plus A2's own reference
limiter (``sim.a2_env.govern``, the one A2's own environment applies): before an action is
sent it is reduced so that the reference stays within the tracking leash of the measured
joint and inside A2's interior joint margins, evaluated once per 20 ms decision from the
robot's own joint positions and own reference, exactly as tools/a2_in_a1_env.py does with
``--governor a2``. Why: the release lets a reference reach the joint limit itself and stops
the bout when the measured joint is on it (tolerance 1e-6 rad), so a player that holds a
joint against its bound ends every bout. ``margins_deg`` replaces A2's margin of single
joints (A2's own: 1 deg on J1 and J5, 5 deg elsewhere). The policy's entries 35:49 (its last
action and the axes the limiter held back) are then the limiter's, as in A2's own training.

Observation: the release gives each robot its 89 public values. The policy input is
[public 0:83, 1, 1, public 83:89] (the two A2 task flags of a free match are constant 1),
the same mapping as tools/a2_in_a1_env.py with ``--governor env``. The policy's own-control
entries (28:49) are therefore the release's, not A2's.
Action: the 7 increments, clipped to [-1, 1], sent as they are.
Reward of a step: own new points minus the opponent's new points, from the release's score
(checked against the release's own ``rl_reward`` on every step).
A stop: the release's ``round_isolation.disposition`` decides. ``keep_prefix`` is reported as
'safety_stop' (the trainer keeps the steps up to the previous observation, drops the
interrupted decision and bootstraps the cut; the release names the same boundary,
``previous_control_observation``). Anything else, an ``invalid`` flag, or an exception in the
environment is reported as 'invalid' (the trainer discards the bout).
Not available here: targeted goals, drills, practice games and distance shaping (the
clearance functions return 0), blade-contact time.
"""
from __future__ import annotations

import os
import pickle
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from .a2_env import OPPONENT_OBS, OTHER, SLOTS, A2Config, govern

SERVER = Path(__file__).resolve().parents[1]/'tools'/'a2_a1env_server.py'
MAX_DECISIONS = 1500


def identify(release, python=sys.executable):
    """Release receipt, physics digest and the release's own labels (builds one environment)."""
    import json
    out = subprocess.run([python, '-I', '-B', str(SERVER), str(release), '--identify'], capture_output=True, check=True)
    return json.loads(out.stdout)


class A1ReleaseDuel:
    weapon_contact_ticks = 0            # not reported by the release per bout

    def __init__(self, release, python=sys.executable, governor=None):
        self.release, self.python, self.proc = str(Path(release).resolve()), python, None
        self.guard_opponent_obs = None
        self.governor = governor
        self._spawn()
        if governor is not None:
            cfg = A2Config()
            margin = np.array(cfg.joint_margin_rad, float)
            for j, deg in governor.get('margins_deg', {}).items():
                margin[int(j)] = np.radians(float(deg))
            self.interior = (self.joint_low+margin, self.joint_high-margin)
            self.ref_step, self.leash = cfg.max_reference_speed_rad_s*.01, cfg.tracking_leash_rad
        self._clear()

    # ------------------------------------------------------------- process
    def _spawn(self):
        self.close()
        self.proc = subprocess.Popen([self.python, '-I', '-B', str(SERVER), self.release],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        ready = self._recv()
        if not ready.get('ready'):
            raise RuntimeError(f'A1 release environment did not start: {ready}')
        self.joint_low, self.joint_high = np.asarray(ready['joint_low'], float), np.asarray(ready['joint_high'], float)

    def _send(self, obj):
        data = pickle.dumps(obj, 4)
        self.proc.stdin.write(struct.pack('<I', len(data))+data)
        self.proc.stdin.flush()

    def _recv(self):
        head = self.proc.stdout.read(4)
        if len(head) < 4:
            raise RuntimeError('A1 release environment process ended')
        return pickle.loads(self.proc.stdout.read(struct.unpack('<I', head)[0]))

    def _call(self, msg):
        try:
            self._send(msg)
            return self._recv()
        except (RuntimeError, BrokenPipeError, OSError) as exc:     # the process died: start a new one
            self._spawn()
            return {'error': f'environment process restarted: {exc}'}

    def close(self):
        if self.proc is not None:
            try:
                self._send(('close',))
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
            self.proc = None

    # ------------------------------------------------------------ interface
    def _clear(self):
        self.score, self.events, self.unresolved, self.tick, self.decisions = {s: 0 for s in SLOTS}, [], 0, 0, 0
        self.done = True
        self.memory = {s: (np.zeros(7), np.zeros(7)) for s in SLOTS}     # the limiter's (last action, held axes)

    def _obs(self, public):
        out = {}
        for i, s in enumerate(SLOTS):
            x = public[i, :83].copy()
            if self.governor is not None:               # A2's private control state, kept by the limiter
                x[35:42], x[42:49] = self.memory[s]
            out[s] = np.concatenate([x, [1., 1.], public[i, 83:89]])
        return out

    def reset(self, goal=None, defender=None, match=True, episode_s=None):
        if goal is not None or defender is not None or not match or episode_s is not None:
            raise ValueError('the A1 release environment plays the free 30 s match only')
        for _ in range(3):
            r = self._call(('reset',))
            if 'error' not in r:
                break
        else:
            raise RuntimeError(f"A1 release environment cannot reset: {r['error']}")
        self._clear()
        self.done = False
        self.q, self.q_ref = r['q'], r['q_ref']
        obs = self._obs(r['obs'])
        if self.guard_opponent_obs is None:
            self.guard_opponent_obs = obs['a1'][OPPONENT_OBS].copy()
        return obs

    def step(self, actions):
        if self.done:
            raise RuntimeError('step() after the end of a bout')
        a = np.stack([np.clip(np.asarray(actions[s], np.float64), -1., 1.) for s in SLOTS])
        if self.governor is not None:
            decided, a = a, np.empty_like(a)
            for i, s in enumerate(SLOTS):
                ref, held = self.q_ref[i].copy(), np.zeros(7, bool)
                for _ in range(2):                      # the two 10 ms control periods of this decision
                    ref, h = govern(self.q[i], ref, decided[i], self.interior, self.ref_step, self.leash)
                    held |= h
                a[i] = np.clip((ref-self.q_ref[i])/(2*self.ref_step), -1., 1.)
                self.memory[s] = (decided[i].copy(), held.astype(float))
        r = self._call(('step', a))
        zero = {s: 0. for s in SLOTS}
        if 'error' in r:
            # Either the release discarded the round itself (untrusted contact or numerical evidence: no
            # observation, no result, environment rebuilt), or the environment process failed.
            self.done = True
            kind = 'release_gave_no_result' if r.get('discard') else 'environment_error'
            self._diagnose({'status': 'invalid', 'kind': kind, 'error': r['error'], 'stop_contact': r.get('stop_contact'),
                            'traceback': r.get('traceback')})
            return None, zero, True, {'status': 'invalid', 'fault': [f"{kind}:{r['error'][:120]}"],
                                      'tick': self.tick, 'match': True, 'winner': None, 'stop_contact': r.get('stop_contact')}
        self.decisions += 1
        self.q, self.q_ref = r['q'], r['q_ref']
        new = dict(zip(SLOTS, r['score']))
        rewards = {s: float((new[s]-self.score[s])-(new[OTHER[s]]-self.score[OTHER[s]])) for s in SLOTS}
        mismatch = any(np.isfinite(x) and abs(x-rewards[s]) > 1e-9 for s, x in zip(SLOTS, r['reward']))
        self.score, self.events, self.unresolved = new, self.events+r['events'], self.unresolved+r['unresolved']
        if np.isfinite(r['time_s']):
            self.tick = int(round(1000*r['time_s']))
        info = {'status': 'running', 'fault': None, 'tick': self.tick, 'match': True, 'score': dict(new), 'winner': None,
                'release_status': r['status']}
        done = r['done']
        if mismatch:        # the release's reward is not the score difference: never train on it silently
            done, info['status'], info['fault'] = True, 'invalid', ['reward_differs_from_score_difference']
        elif done and r['status'] == 'timed_complete' and not r['invalid']:
            info['status'] = 'timeout'
            x, y = (new[s] for s in SLOTS)
            info['winner'] = None if x == y else SLOTS[int(y > x)]
        elif done:
            keep = r['disposition'] == 'keep_prefix' and not r['invalid']
            info['status'] = 'safety_stop' if keep else 'invalid'
            info['fault'] = r['faults'] or [r['status']]
            info['stop_contact'] = r.get('stop_contact')    # the release's record of the deepest contact, if that stopped it
            self._diagnose({'status': info['status'], 'fault': info['fault'], 'stop_contact': info['stop_contact']})
        elif self.decisions >= MAX_DECISIONS:
            done, info['status'], info['fault'] = True, 'invalid', ['no_termination_after_1500_decisions']
        self.done = done
        return self._obs(r['obs']), rewards, done, info

    def _diagnose(self, row):
        """Diagnosis only (A2_ENV_ERROR_LOG=file): one line per stopped or discarded bout."""
        if os.environ.get('A2_ENV_ERROR_LOG'):
            import json
            with open(os.environ['A2_ENV_ERROR_LOG'], 'a') as f:
                f.write(json.dumps({'decisions': self.decisions, 'tick': self.tick, 'score': self.score, **row})+'\n')

    def tally(self, slot):
        """This slot's match so far. 'unattributed_fouls' counts the release's unresolved-contact
        review entries (one per contact and 1 ms tick), not separate contacts."""
        o, ev = OTHER[slot], self.events
        return {'score_for': self.score[slot], 'score_against': self.score[o],
                'hits_for': sum(k == 'target_hit' and slot in to for k, to in ev),
                'hits_against': sum(k == 'target_hit' and o in to for k, to in ev),
                'own_fouls': sum(k == 'foul' and o in to for k, to in ev),
                'opponent_fouls': sum(k == 'foul' and slot in to for k, to in ev),
                'unattributed_fouls': self.unresolved}

    # shaping terms of A2's own environment: not computed here (stage 'match' uses none)
    def attack_clearance(self, slot):
        return 0.

    def threat_clearance(self, slot):
        return 0.

    def intercept_gap(self, slot):
        return 0.
