"""A2 continuous joint-target duel on the shared limited RK4/1ms scene.

Physics, control law and rules are the A1 ones, unchanged:
  * ``build_limited_duel`` scene (confirmed joint limits), RK4, 1 ms ticks;
  * ``position_control`` (target + gravity feedforward / kp, clipped) every
    10 ms, then mj_step + mj_forward each tick, exactly like ``A1DuelEnv``;
  * three-region whole-blade swept first touch (``fencing_rules`` math) and the
    approved motion-foul monitor (``training_contacts``), settled with
    ``settle_training_tick``; numerical/evidence faults make the episode
    invalid, never a draw.

What is new here is only the A2 action adapter (the bounded command governor
of ``tools/audit_a2_command_contract.py``, same math) and speed work that must
not change any decision:
  * the scorer runs on blade arrays instead of 210 BladeSection objects and
    only runs the certified bisection when the cheap bound cannot rule out a
    crossing; the bound is the one the original search applies first;
  * the contact monitor is skipped on ticks with no MuJoCo contacts, where the
    original does nothing but clear its pair episodes; its pre-step MjData copy
    is rebuilt from the saved integration state only when it is needed.
``exact_check=True`` runs the original components side by side and raises on
any disagreement (tests and evaluation use it).
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from .fencing_rules import (_DISTANCE_EPS_M, FirstTouchScorer, _first_strictly_negative,
                            _motion_bound_arrays, _UnresolvedSweep, blade_sections_from_scene)
from .blade_geometry import blade_collision_geom_ids
from .manual_duel import position_control
from .training_contacts import (TrainingContactMonitor, TrainingEnvironmentError,
                                settle_training_tick)
from .triangle_task import REGIONS, TriangleGeometry

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT/'assets/a1_pose_bank_v1/catalog.json'
PROFILE = ROOT/'config/a1_runtime_rk4_candidate.json'
SLOTS = ('a1', 'a2')
OTHER = {'a1': 'a2', 'a2': 'a1'}
# Observer frame: a2's base is a1's mirrored by the rigid 180-degree yaw.
MIRROR = np.array([-1., -1., 1.])
GAMMA_PER_S = 1/120.
# Policy-input layout (``observation_layout`` lists every entry):
#   [0:83]  physical observation + own control state (v1-v3 policies read obs[:83])
#   [83:85] task-mode flags [own hits count, opponent hits count]; 1/1 in every ordinary
#           game and in a match (v4-v6 policies read obs[:85])
#   [85:91] public match state: own score, opponent score, own can-score, opponent
#           can-score, own re-arm progress, opponent re-arm progress
# The team's 89-value public observation is obs[PUBLIC_OBS] = the 83 + the 6 match entries.
OBS_DIM = 91
FLAG_OBS_DIM = 85
LEGACY_OBS_DIM = 83
PUBLIC_OBS = np.r_[0:83, 85:91]
SCORE_OBS_SCALE = 1.          # score entries are raw points, as in A1's timed_scoring.public_fields
# Observation entries that describe the opponent: its q, qd, grip/tip states and its
# blade clearance to the observer's regions (see ``observe``).
OPPONENT_OBS = np.r_[14:28, 61:73, 80:83]
# Contact candidates: solref of both sides' blade + sword-guard collision geoms. CANDIDATES,
# not the shared rules (the scene default is (0.02, 1)); opt-in only. C2 is A2's proposal
# (docs/a2_blade_contact_proposal_zh.md); A1C is the value the A1 side reported using on
# 2026-12-07. One value has to be agreed before any formal A1-vs-A2 test.
CONTACT_C2 = (.003, 1.)
CONTACT_A1C = (.01, 1.)
CONTACTS = {'shared': None, 'c2': CONTACT_C2, 'a1c': CONTACT_A1C}
# 30 s match (cumulative score), as specified by the A1 side on 2026-12-07.
# v2: ordinary scoring follows A1's published sim/timed_scoring.py (origin/A1 9d8db0b, profile
# shared_timed_score_30s_contact_review_candidate_v3); v1 was written from the list alone.
MATCH_RULE_VERSION = 'a2_match30_v2_candidate'
REARM_CLEAR_M = .002          # whole blade this far outside every active region ...
REARM_TICKS = 20              # ... for 20 ms from its first clear 1 ms sample before it can score again
# Faults that stop a bout as a mechanical safety stop; every other fault is a
# numerical/evidence fault ('invalid'). Neither is a foul, a point or a draw.
SAFETY_FAULTS = ('excessive_proxy_penetration', 'unidentified_joint_limit_assistance',
                 'joint_left_hypothetical_range', 'native_actuator_cap_exceeded',
                 'governor_q_outside_physical_bounds')


def contact_solref(name):
    """'shared' | 'c2' | 'a1c' | 'TIMECONST,DAMPRATIO' -> None or a solref pair."""
    if name is None or isinstance(name, tuple):
        return name
    if name in CONTACTS:
        return CONTACTS[name]
    try:
        tc, dr = (float(x) for x in name.split(','))
    except ValueError:
        raise ValueError(f"contact must be one of {sorted(CONTACTS)} or 'timeconst,dampratio'") from None
    return (tc, dr)


def contact_label(solref):
    return 'shared' if solref is None else 'contact_candidate_bladeguard_solref_%g_%g' % tuple(solref)


@dataclass
class A2Config:
    episode_s: float = 30.
    max_reference_speed_rad_s: float = 2.
    tracking_leash_rad: float = .10
    # Reference interior margin per joint. J1 and J5 keep 1 deg: the common guard sits 1.7 deg from the J1 limit and A1's
    # cut_down_center (the only library attack on 'upper') comes within 1.43 deg of the
    # J5 lower limit, so 5 deg made 'upper' unreachable. 5 deg elsewhere (J3/J5 limit
    # faults at 1 deg in the pilot; A1 stays >9.6 deg from those limits).
    joint_margin_rad: tuple = tuple(np.deg2rad([5., 1., 5., 5., 5., 1., 5.]).tolist())
    exact_check: bool = False
    # None = the shared scene unchanged. A (timeconst, dampratio) pair sets the solref of
    # both sides' blade and sword-guard collision geoms (contact candidate, see CONTACT_C2).
    blade_contact_solref: tuple | None = None
    # True: every game is a match (cumulative score, see ``A2Duel.reset``) unless reset says otherwise.
    match: bool = False


def _runtime_cfg():
    from .a1_runtime import load_runtime_profile
    return load_runtime_profile(PROFILE).runtime_config()


def compile_scene(output):
    """Build the limited duel once (needs ~4.5 GB) and save MJB + metadata."""
    from .a1_runtime import apply_runtime_profile, load_runtime_profile
    from .limited_duel import build_limited_duel
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(CATALOG.read_text())
    guard = catalog['guards'][catalog['initial_guard']]['qpos_rad']
    scene = build_limited_duel(1.75, initial_qpos=guard)
    apply_runtime_profile(scene, load_runtime_profile(PROFILE))
    mujoco.mj_saveModel(scene.model, str(output/'scene.mjb'))
    (output/'scene.xml').write_text(scene.spec.to_xml())
    meta = {'guard_qpos_rad': guard, 'initial_guard': catalog['initial_guard'],
            'scoring': {k: catalog['scoring'][k] for k in ('base_distance', 'regions')},
            'agents': {s: {'prefix': a['prefix'], 'qpos_ids': a['qpos_ids'].tolist(),
                           'dof_ids': a['dof_ids'].tolist(), 'actuator_ids': a['actuator_ids'].tolist(),
                           'sites': {k: int(v) for k, v in a['sites'].items()},
                           'placement': a['placement']} for s, a in scene.agents.items()},
            'source_hashes': scene.source_hashes, 'runtime_config': _runtime_cfg()}
    (output/'scene_meta.json').write_text(json.dumps(meta, indent=1, default=float))
    return output


def _point_distances(points, starts, ends, radii):
    """``fencing_rules._point_cylinder_distances`` for several points at once.

    Same elementwise formula and per-row reductions, so each row is
    bit-identical to the scalar-point version (checked in tests).
    """
    axis = ends-starts
    length = np.linalg.norm(axis, axis=1)
    direction = axis/length[:, None]
    offset = points[:, None, :]-starts[None]
    axial = np.sum(offset*direction[None], axis=2)
    radial = offset-axial[..., None]*direction[None]
    radial_distance = np.linalg.norm(radial, axis=2)
    return np.hypot(np.maximum(0., radial_distance-radii[None]),
                    np.maximum(np.maximum(0., -axial), axial-length[None]))


def govern(q, r, action, interior, step, leash):
    """``bounded_command_step`` of the audit contract, without copies/checks.

    Returns (accepted q_ref, governed-axis flags). ``step`` = v_ref_max * h.
    """
    desired = r+action*step
    low = np.maximum.reduce((interior[0], r-step, np.minimum(r, q-leash)))
    high = np.minimum.reduce((interior[1], r+step, np.maximum(r, q+leash)))
    return np.clip(desired, low, high), (desired < low) | (desired > high)


def _batched_distances(centers, starts, ends, radii):
    """Distances from each owner's 3 centres to its sections: (2,3,N)."""
    axis = ends-starts
    length = np.linalg.norm(axis, axis=2)
    direction = axis/length[..., None]
    offset = centers[:, :, None, :]-starts[:, None]
    axial = np.sum(offset*direction[:, None], axis=3)
    radial = offset-axial[..., None]*direction[:, None]
    radial_distance = np.linalg.norm(radial, axis=3)
    return np.hypot(np.maximum(0., radial_distance-radii[:, None]),
                    np.maximum(np.maximum(0., -axial), axial-length[:, None]))


def _batched_bound(s0, e0, s1, e1, radii):
    """``_motion_bound_arrays`` for both owners at once: (2,) or None."""
    axis = e0-s0
    delta = (e1-s1)-axis
    dd = np.sum(delta*delta, axis=2)
    fraction = np.zeros_like(dd)
    np.divide(-np.sum(axis*delta, axis=2), dd, out=fraction, where=dd != 0)
    fraction = np.clip(fraction, 0., 1.)
    minimum_length = np.linalg.norm(axis+fraction[..., None]*delta, axis=2)
    if np.any(minimum_length <= 1e-10):
        return None
    speed = np.maximum(np.linalg.norm(s1-s0, axis=2), np.linalg.norm(e1-e0, axis=2))
    return np.max(speed+radii*np.linalg.norm(delta, axis=2)/minimum_length, axis=1)


class SweptRegionScorer:
    """Three-region version of ``FirstTouchScorer.update`` on arrays.

    One independent armed/unarmed state per (attacker, region), as in
    ``audit_recorded_triangle``. ``update`` returns the (attacker, region)
    outside->inside entries certified in this physics step.

    Fast path: one batched distance pass per tick at the exact new blade
    positions (reused as the next tick's exact sample(0)) and the original
    first-interval test with a 1e-12 m safety margin. Anything that is not
    clearly crossing-free runs the original search code (``_search``).
    """
    SAFETY_M = 1e-12

    def __init__(self, centers, radius, radii):
        self.centers = {s: np.asarray(centers[s], float) for s in SLOTS}   # (3,3) per attacker
        self.C = np.stack([self.centers[s] for s in SLOTS])
        self.radius, self.radii = float(radius), radii
        self.R = np.stack([radii[s] for s in SLOTS])
        self.armed = {s: [None]*len(REGIONS) for s in SLOTS}
        self.initial_overlap, self.failure, self.prev = [], None, None
        self.clearance = {s: np.full(len(REGIONS), np.inf) for s in SLOTS}

    def _gaps(self, S, E):
        return _batched_distances(self.C, S, E, self.R).min(axis=2)-self.radius

    def start(self, blades):
        self.prev = blades
        self.S0 = np.stack([blades[s][0] for s in SLOTS])
        self.E0 = np.stack([blades[s][1] for s in SLOTS])
        self.g0 = self._gaps(self.S0, self.E0)
        for i, s in enumerate(SLOTS):
            self.clearance[s] = self.g0[i]
            for r in range(len(REGIONS)):
                self.armed[s][r] = bool(self.g0[i, r] > _DISTANCE_EPS_M)
                if not self.armed[s][r]:
                    self.initial_overlap.append((s, REGIONS[r]))

    def update(self, blades):
        entries = []
        S1 = np.stack([blades[s][0] for s in SLOTS])
        E1 = np.stack([blades[s][1] for s in SLOTS])
        g1 = self._gaps(S1, E1)
        bound = _batched_bound(self.S0, self.E0, S1, E1, self.R)
        eps, margin = _DISTANCE_EPS_M, self.SAFETY_M
        for i, s in enumerate(SLOTS):
            self.clearance[s] = g1[i]
            for r in range(len(REGIONS)):
                sign = 1. if self.armed[s][r] else -1.
                a, b = sign*self.g0[i, r], sign*g1[i, r]
                if bound is not None and a >= -eps and .5*(a+b-bound[i])-1e-14 >= -eps+margin:
                    continue
                s0, e0 = self.prev[s]
                s1, e1 = blades[s]
                ds, de = s1-s0, e1-e0
                try:
                    exact_bound = _motion_bound_arrays(s0, e0, s1, e1, self.radii[s])
                except _UnresolvedSweep as error:
                    self.failure = str(error)
                    continue
                entries.extend((s, REGIONS[r]) for _ in range(
                    self._search(s, r, s0, e0, ds, de, self.radii[s], exact_bound)))
        self.prev, self.S0, self.E0, self.g0 = blades, S1, E1, g1
        return entries

    def _search(self, s, r, s0, e0, ds, de, radii, bound):
        """The original per-owner loop for one region; returns entry count."""
        center, cache = self.centers[s][r], {}

        def sample(fraction):
            if fraction not in cache:
                d = _point_distances(center[None], s0+fraction*ds, e0+fraction*de, radii)[0]
                cache[fraction] = float(d.min()-self.radius)
            return cache[fraction]
        sample(0.)
        cursor, budget, count = 0., [0], 0
        try:
            for _ in range(32):
                sign = 1. if self.armed[s][r] else -1.
                crossing = _first_strictly_negative(lambda f: sign*sample(f), cursor, 1., bound,
                                                    evaluation_budget=budget)
                if crossing is None:
                    break
                fraction, _ = crossing
                count += bool(self.armed[s][r])
                self.armed[s][r] = not self.armed[s][r]
                cursor = fraction
                if cursor >= 1.:
                    break
            else:
                raise _UnresolvedSweep('too_many_entry_exit_transitions_in_one_step')
        except _UnresolvedSweep as error:
            self.failure = str(error)
        return count


class GatedContactMonitor(TrainingContactMonitor):
    """Same verdicts; skips contact-free ticks and copies MjData lazily."""
    def reset(self, scene):
        super().reset(scene)
        self._state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self._saved = np.empty(mujoco.mj_stateSize(scene.model, self._state_spec))
        self._scratch = mujoco.MjData(scene.model)

    def capture_before_step(self, scene):
        if self._before is not None or abs(float(scene.data.time)-self._last_time) > 1e-9:
            raise TrainingEnvironmentError({'status': 'evidence_error', 'reason': 'noncontiguous_pre_step_capture'})
        mujoco.mj_getState(scene.model, scene.data, self._saved, self._state_spec)
        self._before = True

    def inspect(self, scene, physics_tick):
        if scene.data.ncon:
            mujoco.mj_setState(scene.model, self._scratch, self._saved, self._state_spec)
            mujoco.mj_forward(scene.model, self._scratch)
            self._before = self._scratch
            return super().inspect(scene, physics_tick)
        now = float(scene.data.time)
        if (self._before is None or physics_tick != self._last_tick+1
                or abs(now-self._last_time-self.dt) > 1e-9):
            raise TrainingEnvironmentError({'status': 'evidence_error', 'reason': 'missing_or_noncontiguous_native_frame'})
        self._before, self._episodes = None, {}
        self._last_time, self._last_tick = now, physics_tick
        return {'verdicts': [], 'numerical_faults': [], 'contacts': []}


class _SettledEpisode(dict):
    """Match mode: a contact episode between parties whose sustained foul was already
    settled once. The shared monitor makes any later forbidden-force tick of a contact
    whose material points moved an evidence error (right for the FIRST settlement, where
    it protects the attribution). A settled contact instead keeps emitting its cached
    verdicts, which the match referee ignores while the foul is latched."""
    def __getitem__(self, key):
        return False if key == 'manifold_identity_lost' else super().__getitem__(key)


def _hold_settled(monitor, latched, party_of):
    """Wrap every contact episode between latched parties; unwrap the others."""
    for key, episode in monitor._episodes.items():
        held = party_of(key) in latched
        if held != isinstance(episode, _SettledEpisode):
            # released: a contact that outlived its settled foul has no usable first-contact evidence
            monitor._episodes[key] = _SettledEpisode(episode) if held else dict(episode, manifold_identity_lost=True)


def _nearest_on_segments(p, starts, ends):
    """Point nearest to p on a set of segments (starts[i], ends[i])."""
    d = ends-starts
    t = np.clip(np.sum((p-starts)*d, 1)/np.maximum(np.sum(d*d, 1), 1e-12), 0., 1.)
    q = starts+t[:, None]*d
    return q[int(np.argmin(np.linalg.norm(q-p, axis=1)))]


class A2Duel:
    """Two slots, each driven by a 7-D action in [-1,1] every 20 ms.

    ``reset(goal=None)`` -> obs dict (goal=None: unrestricted, any region
    scores; goal=region: TriangleTask 'region_targeted', the public goal is in
    both observations and only that region scores); ``step({'a1': a, 'a2': a})`` ->
    (obs, rewards, done, info). ``info['status']`` is 'ongoing', a terminal
    settlement status, 'timeout' or 'invalid' (with ``info['fault']``).
    """
    def __init__(self, scene_dir, config: A2Config = A2Config()):
        scene_dir = Path(scene_dir)
        self.cfg = config
        self.meta = json.loads((scene_dir/'scene_meta.json').read_text())
        self.rt = self.meta['runtime_config']
        model = mujoco.MjModel.from_binary_path(str(scene_dir/'scene.mjb'))
        if model.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4 or model.opt.timestep != .001:
            raise ValueError('Shared RK4/1ms model required')
        agents = {s: dict(a, qpos_ids=np.array(a['qpos_ids']), dof_ids=np.array(a['dof_ids']),
                          actuator_ids=np.array(a['actuator_ids'])) for s, a in self.meta['agents'].items()}
        self.scene = SimpleNamespace(model=model, data=mujoco.MjData(model), agents=agents)
        self.gravity = mujoco.MjData(model)
        self.guard = np.asarray(self.meta['guard_qpos_rad'], float)
        jid = [int(np.flatnonzero(model.jnt_qposadr == q)[0]) for q in agents['a1']['qpos_ids']]
        self.bounds = model.jnt_range[jid].copy()
        self.lo, self.hi = self.bounds[:, 0], self.bounds[:, 1]
        self.mid, self.half = self.bounds.mean(1), .5*(self.hi-self.lo)
        margin = np.broadcast_to(np.asarray(config.joint_margin_rad, float), (7,))
        self.interior = (self.lo+margin, self.hi-margin)
        if np.any(self.guard <= self.interior[0]) or np.any(self.guard >= self.interior[1]):
            raise ValueError('Common guard must lie inside the governor interior')
        self.caps = np.minimum(-model.actuator_forcerange[:, 0], model.actuator_forcerange[:, 1])
        self.blade_ids = {s: np.asarray(blade_collision_geom_ids(model, agents[s]['prefix']), int) for s in SLOTS}
        self.blade_r = {s: model.geom_size[self.blade_ids[s], 0].copy() for s in SLOTS}
        self.blade_h = {s: model.geom_size[self.blade_ids[s], 1, None].copy() for s in SLOTS}
        guard_ids = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{agents[s]['prefix']}shinai_guard_collision")
                     for s in SLOTS}
        # owner code (1 = a1, 2 = a2) of every blade/guard collision geom, 0 elsewhere
        self.weapon_owner = np.zeros(model.ngeom, int)
        for i, s in enumerate(SLOTS):
            self.weapon_owner[self.blade_ids[s]] = i+1
            if guard_ids[s] >= 0:
                self.weapon_owner[guard_ids[s]] = i+1
        if config.blade_contact_solref is not None:
            ids = np.flatnonzero(self.weapon_owner)
            if len(ids) != sum(len(self.blade_ids[s])+1 for s in SLOTS):
                raise ValueError('blade/guard collision geoms not found')
            model.geom_solref[ids] = np.asarray(config.blade_contact_solref, float)
        self.physics_version = contact_label(config.blade_contact_solref)
        # 1 = blade, 2 = sword guard, 0 = anything else (for the legal weapon pairs of duel_scene.classify_contact)
        self.weapon_kind = np.zeros(model.ngeom, int)
        for s in SLOTS:
            self.weapon_kind[self.blade_ids[s]] = 1
            if guard_ids[s] >= 0:
                self.weapon_kind[guard_ids[s]] = 2
        self.geom_owner = [(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '')[:2] for g in range(model.ngeom)]
        geometry = TriangleGeometry.from_mapping(self.meta['scoring'])
        # Attacker s scores on the OTHER slot's regions.
        self.region_centers = {s: np.array([geometry.world_center(r, OTHER[s]) for r in REGIONS]) for s in SLOTS}
        self.region_radius = geometry.regions[0].radius
        self.base = {'a1': np.zeros(3), 'a2': np.array([geometry.base_distance, 0., 0.])}
        self.frame = {'a1': np.ones(3), 'a2': MIRROR}
        self.episode_ticks = int(round(config.episode_s/.001))
        self.limit_type = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
        self._jac = np.zeros((3, model.nv))

    # ---------------------------------------------------------------- helpers
    def _blades(self):
        d = self.scene.data
        out = {}
        for s in SLOTS:
            ids = self.blade_ids[s]
            direction = d.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]
            centers = d.geom_xpos[ids]
            out[s] = (centers-self.blade_h[s]*direction, centers+self.blade_h[s]*direction)
        return out

    def _control(self):
        position_control(self.scene, self.gravity, self.q_ref)
        mujoco.mj_forward(self.scene.model, self.scene.data)

    def _govern(self, slot, action):
        q = self.scene.data.qpos[self.scene.agents[slot]['qpos_ids']]
        if np.any(q < self.lo) or np.any(q > self.hi):
            return 'governor_q_outside_physical_bounds'
        self.q_ref[slot], self.governed[slot] = govern(
            q, self.q_ref[slot], action, self.interior, self.cfg.max_reference_speed_rad_s*.01,
            self.cfg.tracking_leash_rad)
        return None

    def _faults(self):
        m, d = self.scene.model, self.scene.data
        f = []
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and np.isfinite(d.qacc).all()
                and np.isfinite(d.ctrl).all() and np.isfinite(d.actuator_force).all()):
            f.append('nonfinite_native_state')
        if d.warning.number.any():
            f.append('mujoco_warning')
        if np.any(np.abs(d.actuator_force) > self.caps+1e-6):
            f.append('native_actuator_cap_exceeded')
        if d.ncon and -d.contact.dist.min() > self.rt['penetration_limit_m']:
            f.append('excessive_proxy_penetration')
        if d.nefc:
            lim = d.efc_type[:d.nefc] == self.limit_type
            if lim.any() and np.abs(d.efc_force[:d.nefc][lim]).max() > self.rt['hypothetical_limit_force_ceiling_nm']:
                over = np.abs(d.efc_force[:d.nefc]) > self.rt['hypothetical_limit_force_ceiling_nm']
                joints = sorted({m.joint(int(j)).name for j in d.efc_id[:d.nefc][lim & over]})
                f.append('unidentified_joint_limit_assistance:'+','.join(joints))
        if np.min(np.minimum(d.qpos-m.jnt_range[:, 0], m.jnt_range[:, 1]-d.qpos)) < -.005:
            f.append('joint_left_hypothetical_range')
        if self.scorer.failure:
            f.append(f'scorer:{self.scorer.failure}')
        return f

    def _local(self, slot, p):
        return self.frame[slot]*(p-self.base[slot])

    def _site_state(self, slot, owner, site):
        m, d = self.scene.model, self.scene.data
        sid = self.scene.agents[owner]['sites'][site]
        mujoco.mj_jacSite(m, d, self._jac, None, sid)
        return self._local(slot, d.site_xpos[sid]), self.frame[slot]*(self._jac@d.qvel)

    def observe(self, slot):
        d, ag = self.scene.data, self.scene.agents
        o = OTHER[slot]
        q, qd = d.qpos[ag[slot]['qpos_ids']], d.qvel[ag[slot]['dof_ids']]
        oq, oqd = d.qpos[ag[o]['qpos_ids']], d.qvel[ag[o]['dof_ids']]
        parts = [(q-self.mid)/self.half, qd/4., (oq-self.mid)/self.half, oqd/4.,
                 (self.q_ref[slot]-q)/self.cfg.tracking_leash_rad, self.last_action[slot],
                 self.governed[slot].astype(float)]
        for owner in (slot, o):
            for site in ('shinai_grip', 'shinai_tip'):
                p, v = self._site_state(slot, owner, site)
                parts += [p, v/5.]
        goal = np.zeros(3)
        if self.goal is not None:
            goal[REGIONS.index(self.goal)] = 1.
        remaining = 1.-self.tick/self.episode_ticks
        # Own blade to the opponent's regions, and the opponent's blade to ours.
        parts += [goal, [remaining], np.minimum(self.scorer.clearance[slot], 1.),
                  np.minimum(self.scorer.clearance[o], 1.), [float(self.scoring[slot]), float(self.scoring[o])],
                  [self.score[slot]*SCORE_OBS_SCALE, self.score[o]*SCORE_OBS_SCALE,
                   float(self.can_score(slot)), float(self.can_score(o)), self.rearm_progress(slot), self.rearm_progress(o)]]
        return np.concatenate(parts).astype(np.float32)

    def can_score(self, slot):
        """Would an entry of this slot's blade into an active region score now?"""
        return self.scoring[slot] and self.armed[slot]

    def rearm_progress(self, slot):
        """1 when armed; else the fraction of the 20 ms clear time done (0 while not clear)."""
        since = self.clear_since[slot]
        return 1. if self.armed[slot] else 0. if since is None else min(1., (self.tick-since)/REARM_TICKS)

    def attack_clearance(self, slot):
        """Own blade clearance to the active opponent region(s), metres >= 0."""
        c = self.scorer.clearance[slot]
        c = c[REGIONS.index(self.goal)] if self.goal is not None else c.min()
        return max(0., float(c))

    def threat_clearance(self, slot):
        """The opponent blade's clearance to this slot's active region(s), metres >= 0."""
        return self.attack_clearance(OTHER[slot])

    def intercept_gap(self, slot, standoff=.25):
        """Training-shaping helper only (never read by the referee or the observation):
        distance (m) from this slot's blade to the interception point P = C + s*u, where
        C is this slot's active region centre (nearest to the opponent blade when no
        goal is set), u the unit vector from C to the opponent-blade point nearest C,
        and s = min(standoff, 0.8*|that distance|): a point between the target and
        the incoming blade. Same construction as a2_defence.ScriptedBlock."""
        o = OTHER[slot]
        r = REGIONS.index(self.goal) if self.goal is not None else int(np.argmin(self.scorer.clearance[o]))
        C = self.region_centers[o][r]
        blades = self._blades()
        Q = _nearest_on_segments(C, *blades[o])
        u = Q-C
        dist = float(np.linalg.norm(u))
        P = C+min(standoff, .8*dist)*u/max(dist, 1e-9)
        return float(np.linalg.norm(_nearest_on_segments(P, *blades[slot])-P))

    # -------------------------------------------------------------- episode
    def reset(self, goal=None, defender=None, episode_s=None, match=None):
        """``defender``: defence drill (public task mode in both observations).
        Only the other slot's entries into the public ``goal`` region count; the
        defender cannot score. Fouls, faults and timeout are unchanged.

        ``match`` (default: the config's): the 30 s match of MATCH_RULE_VERSION instead
        of first touch. The clock starts here, both robots at rest in the common guard.
          * a valid entry scores 1 point for the attacker (both sides in the same tick:
            1 each) and play continues, no reset; the bout ends when the time is up and
            the higher score wins;
          * after a scored hit the same blade scores again only once the whole blade has
            been more than REARM_CLEAR_M outside every active region for REARM_TICKS;
          * a new foul gives the other robot 1 point for each robot reliably responsible
            (a double foul: one point each way); a contact that cannot be attributed is
            recorded without a point; a sustained forbidden contact between the same
            parties is settled once (they must not touch for REARM_TICKS before the next);
            in a tick with a new attributed foul no hit scores, and that entry is used up;
          * step reward = own new points - opponent's new points, nothing else;
          * a fault stops the bout: status 'safety_stop' (SAFETY_FAULTS) or 'invalid'
            (numerical/evidence). Neither gives points; ``info['score']`` is the score
            up to the stop."""
        if goal is not None and goal not in REGIONS:
            raise ValueError('Goal must be None (unrestricted) or a public region name')
        if defender is not None and (defender not in SLOTS or goal is None):
            raise ValueError('A defence drill needs a defender slot and a public goal')
        self.scoring = {s: defender != s for s in SLOTS}
        self.match = self.cfg.match if match is None else bool(match)
        self.score = {s: 0 for s in SLOTS}
        self.armed = {s: True for s in SLOTS}
        self.clear_since = {s: None for s in SLOTS}
        self.foul_latch, self.events = {}, []
        self.episode_ticks = int(round((episode_s or self.cfg.episode_s)/.001))
        m, d = self.scene.model, self.scene.data
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for s in SLOTS:
            if not np.array_equal(d.qpos[self.scene.agents[s]['qpos_ids']], self.guard):
                raise ValueError('Keyframe is not the common guard')
        mujoco.mj_forward(m, d)
        self.goal, self.tick = goal, 0
        self.q_ref = {s: self.guard.copy() for s in SLOTS}
        self.governed = {s: np.zeros(7, bool) for s in SLOTS}
        self.last_action = {s: np.zeros(7) for s in SLOTS}
        self._control()
        blades = self._blades()
        self.scorer = SweptRegionScorer(self.region_centers, self.region_radius, self.blade_r)
        self.scorer.start(blades)
        self.monitor = GatedContactMonitor(self.scene, self.rt)
        if self.cfg.exact_check:
            self._exact_start()
        faults = self._faults()
        if self.scorer.initial_overlap:
            faults.append('initial_blade_target_overlap')
        if d.ncon:
            faults.append('initial_contact')
        if faults:
            raise TrainingEnvironmentError({'status': 'reset_error', 'faults': faults})
        self.done, self._events_seen = False, 0
        self.weapon_contact_ticks, self.first_weapon_contact_tick = 0, None
        obs = {s: self.observe(s) for s in SLOTS}
        # Opponent entries of an opponent holding the common guard (identical for both slots).
        self.guard_opponent_obs = obs['a1'][OPPONENT_OBS].copy()
        return obs

    def _weapon_contact(self):
        d = self.scene.data
        n = d.ncon
        if not n:
            return False
        a, b = self.weapon_owner[d.contact.geom1[:n]], self.weapon_owner[d.contact.geom2[:n]]
        return bool(np.any((a > 0) & (b > 0) & (a != b)))

    def step(self, actions):
        if self.done:
            raise RuntimeError('reset() required')
        m, d = self.scene.model, self.scene.data
        acts = {s: np.clip(np.asarray(actions[s], float), -1., 1.) for s in SLOTS}
        info = {'status': 'ongoing', 'entries': []}
        rewards = {s: 0. for s in SLOTS}
        for _ in range(2):                       # two 10 ms control periods
            for s in SLOTS:
                fault = self._govern(s, acts[s])
                if fault:
                    return self._invalid([fault], info)
            self._control()
            for _ in range(10):
                self.monitor.capture_before_step(self.scene)
                if self.cfg.exact_check:
                    self._exact_before = copy.copy(d)
                mujoco.mj_step(m, d)
                mujoco.mj_forward(m, d)
                self.tick += 1
                entries = self.scorer.update(self._blades())
                if self.scene.data.ncon and self._weapon_contact():
                    self.weapon_contact_ticks += 1
                    if self.first_weapon_contact_tick is None:
                        self.first_weapon_contact_tick = self.tick
                try:
                    report = self.monitor.inspect(self.scene, self.tick)
                except TrainingEnvironmentError as exc:
                    return self._invalid([exc.details.get('reason', 'evidence_error')], info)
                faults = report['numerical_faults']+self._faults()
                if self.cfg.exact_check:
                    self._exact_compare(entries, report)
                active = REGIONS if self.goal is None else (self.goal,)
                info['entries'] += [(self.tick, s, r) for s, r in entries]
                if self.match:
                    try:
                        gained = self._match_tick(entries, active, report['verdicts'], faults)
                    except TrainingEnvironmentError as exc:
                        return self._invalid(faults or [exc.details.get('status', 'evidence_error')], info)
                    for s in SLOTS:
                        rewards[s] += gained[s]-gained[OTHER[s]]
                    continue
                hits = sorted({s for s, r in entries if r in active and self.scoring[s]})
                if report['verdicts'] or hits or faults:
                    try:
                        settlement = settle_training_tick(self.tick, contacts=report['verdicts'],
                                                          hit_agents=hits, numerical_faults=faults)
                    except TrainingEnvironmentError as exc:
                        return self._invalid(faults or [exc.details.get('status', 'evidence_error')], info)
                    if settlement['terminal']:
                        self.done = True
                        info.update(status=settlement['status'], winner=settlement['match_winner'],
                                    responsible=settlement['responsible_owners'], tick=self.tick,
                                    fouls=sorted({(v['category'], v['status'], ','.join(v['responsible_owners']))
                                                  for v in report['verdicts']}))
                        rewards = dict(settlement['rl_reward'])
                        break
            if self.done:
                break
            if self.tick >= self.episode_ticks:
                self.done = True
                info.update(status='timeout', winner=None, tick=self.tick)
                break
        self.last_action = acts
        info.update(tick=self.tick, time_s=self.tick*.001)
        if self.match:
            self._match_info(info)
        return {s: self.observe(s) for s in SLOTS}, rewards, self.done, info

    def _invalid(self, faults, info):
        self.done = True
        safety = self.match and all(f.split(':')[0] in SAFETY_FAULTS for f in faults)
        info.update(status='safety_stop' if safety else 'invalid', fault=faults, tick=self.tick, time_s=self.tick*.001)
        if self.match:
            self._match_info(info)
        return None, {s: 0. for s in SLOTS}, True, info

    # ---------------------------------------------------------------- match
    def _legal_pair(self, key):
        """Blade on blade or blade on sword guard of the two robots: the neutral weapon contacts."""
        a, b = key
        return (self.weapon_owner[a] != self.weapon_owner[b] and self.weapon_kind[a]*self.weapon_kind[b] in (1, 2))

    def _party(self, owners):
        """The parties of a contact: ('a1', 'a2'), ('a1',) self, ('a1', 'fl') floor, ..."""
        return tuple(sorted({o or 'fl' for o in owners}))

    def _match_tick(self, entries, active, verdicts, faults):
        """Settle one physics tick of a match. Returns the points gained per slot;
        raises TrainingEnvironmentError on a fault (the caller stops the bout)."""
        tick, gained = self.tick, {s: 0 for s in SLOTS}
        fresh = {}                                   # parties -> verdicts of a foul not settled yet
        for v in verdicts:
            party = self._party(v['owners'])
            if party not in self.foul_latch or party in fresh:
                fresh.setdefault(party, []).append(v)
            self.foul_latch[party] = tick
        if self.foul_latch:
            # a settled foul stays latched while its parties still touch (whatever the force) ...
            for key in self.monitor._episodes:
                party = self._party(self.geom_owner[g] for g in key)
                if party in self.foul_latch and not self._legal_pair(key):
                    self.foul_latch[party] = tick
        # ... and is released once they have been apart for REARM_TICKS
        for party in [p for p, last in self.foul_latch.items() if tick-last >= REARM_TICKS]:
            del self.foul_latch[party]
        monitors = [self.monitor]+([self._exact_monitor] if self.cfg.exact_check else [])
        if self.foul_latch or any(isinstance(e, _SettledEpisode) for m in monitors for e in m._episodes.values()):
            for m in monitors:
                _hold_settled(m, self.foul_latch, lambda key: self._party(self.geom_owner[g] for g in key))
        # re-arm gates first (A1's order): 20 ms since the blade's first sample 2 mm clear of every active region
        idx = [REGIONS.index(r) for r in active]
        for s in SLOTS:
            if self.scorer.clearance[s][idx].min() > REARM_CLEAR_M:
                if self.clear_since[s] is None:
                    self.clear_since[s] = tick
                if tick-self.clear_since[s] >= REARM_TICKS:
                    self.armed[s] = True
            else:
                self.clear_since[s] = None
        entered = sorted({s for s, r in entries if r in active})
        hits = [s for s in entered if self.can_score(s)]
        new = [v for vs in fresh.values() for v in vs]
        # the shared tick rule validates the evidence; raises on a fault or unusable evidence (no points)
        settle_training_tick(tick, contacts=new, hit_agents=hits, numerical_faults=faults)
        # every robot reliably responsible for a new foul gives the other one point (a double foul: one
        # each way); a contact that cannot be attributed is recorded without a point
        guilty = sorted({o for v in new if v['status'] in ('single_foul', 'double_foul') for o in v['responsible_owners']})
        for g in guilty:
            gained[OTHER[g]] += 1
            mine = {p: vs for p, vs in fresh.items() if any(g in v['responsible_owners'] and v['status'] != 'ambiguous_foul' for v in vs)}
            self.events.append({'tick': tick, 'kind': 'foul', 'status': 'double_foul' if len(guilty) == 2 and any(
                                    v['status'] == 'double_foul' for vs in mine.values() for v in vs) else 'foul_win',
                                'parties': sorted(mine), 'by': [g], 'point_to': OTHER[g],
                                'contacts': sorted({(v['category'], v['status']) for vs in mine.values() for v in vs})})
        for party, vs in sorted(fresh.items()):
            if all(v['status'] == 'ambiguous_foul' for v in vs):
                self.events.append({'tick': tick, 'kind': 'foul', 'status': 'ambiguous_foul', 'parties': [party],
                                    'by': sorted({o for v in vs for o in v['responsible_owners']}), 'point_to': None,
                                    'contacts': sorted({(v['category'], v['status']) for v in vs})})
        if not guilty:                               # an attributed new foul precedes a same-tick hit
            for s in hits:
                gained[s] += 1
                self.events.append({'tick': tick, 'kind': 'hit', 'by': s, 'point_to': s,
                                    'regions': sorted({r for a, r in entries if a == s and r in active})})
        for s in entered:                            # an entry uses up the blade's arming even if it did not score
            self.armed[s], self.clear_since[s] = False, None
        for s in SLOTS:
            self.score[s] += gained[s]
        return gained

    def tally(self, slot):
        """This slot's match so far: points and what they came from."""
        o, ev = OTHER[slot], self.events
        return {'score_for': self.score[slot], 'score_against': self.score[o],
                'hits_for': sum(e['kind'] == 'hit' and e['by'] == slot for e in ev),
                'hits_against': sum(e['kind'] == 'hit' and e['by'] == o for e in ev),
                'own_fouls': sum(e['kind'] == 'foul' and e['point_to'] == o for e in ev),
                'opponent_fouls': sum(e['kind'] == 'foul' and e['point_to'] == slot for e in ev),
                'unattributed_fouls': sum(e['kind'] == 'foul' and e['point_to'] is None for e in ev)}

    def _match_info(self, info):
        info.update(match=True, score=dict(self.score), events=[e for e in self.events if e['tick'] > self._events_seen])
        self._events_seen = self.tick
        if self.done:
            a, b = (self.score[s] for s in SLOTS)
            info['winner'] = None if a == b else SLOTS[int(b > a)]

    # ------------------------------------------- side-by-side original rules
    def _exact_start(self):
        geometry = TriangleGeometry.from_mapping(self.meta['scoring'])
        self._exact_scorers = {r.name: FirstTouchScorer(
            {'a1': geometry.world_center(r.name, 'a2'), 'a2': geometry.world_center(r.name, 'a1')}, r.radius)
            for r in geometry.regions}
        self._exact_prev = blade_sections_from_scene(self.scene)
        self._exact_time = float(self.scene.data.time)
        for scorer in self._exact_scorers.values():
            scorer.update(self._exact_prev, self._exact_prev, self._exact_time, self._exact_time)
        self._exact_monitor = TrainingContactMonitor(self.scene, self.rt)

    def _exact_compare(self, entries, report):
        now = float(self.scene.data.time)
        current = blade_sections_from_scene(self.scene)
        exact = []
        for region, scorer in self._exact_scorers.items():
            exact += [(hit['agent'], region) for hit in scorer.update(self._exact_prev, current, self._exact_time, now)]
        self._exact_prev, self._exact_time = current, now
        self._exact_monitor._before = self._exact_before
        exact_report = self._exact_monitor.inspect(self.scene, self.tick)
        strip = lambda vs: sorted(json.dumps({k: v for k, v in x.items()}, sort_keys=True, default=str) for x in vs)
        if sorted(exact) != sorted(entries) or strip(exact_report['verdicts']) != strip(report['verdicts']):
            raise AssertionError({'tick': self.tick, 'fast_entries': entries, 'exact_entries': exact,
                                  'fast_verdicts': report['verdicts'], 'exact_verdicts': exact_report['verdicts']})


def config_dict(cfg):
    return asdict(cfg)


def observation_layout():
    """Every policy-input entry: start, stop, name, definition, and where it sits in the
    89-value public observation (obs[PUBLIC_OBS]); None = not part of it. Positions and
    velocities are in the observer's frame: (world - own base) * (1,1,1) for slot a1 and
    * (-1,-1,1) for slot a2, so both slots see themselves at the origin facing +x."""
    rows = [(0, 7, 'own_q', '(q - joint mid) / joint half-range, J0..J6'),
            (7, 14, 'own_qd', 'joint velocity / 4 rad/s'),
            (14, 21, 'opponent_q', 'as own_q'), (21, 28, 'opponent_qd', 'as own_qd'),
            (28, 35, 'own_reference_error', '(accepted q_ref - q) / tracking leash; A2 control state'),
            (35, 42, 'own_last_action', 'previous action after clipping to [-1,1]; A2 control state'),
            (42, 49, 'own_governed_axes', '1 where the governor clipped the last request; A2 control state'),
            (49, 52, 'own_grip_pos', 'm'), (52, 55, 'own_grip_vel', '/ 5 m/s'),
            (55, 58, 'own_tip_pos', 'm'), (58, 61, 'own_tip_vel', '/ 5 m/s'),
            (61, 64, 'opponent_grip_pos', 'm'), (64, 67, 'opponent_grip_vel', '/ 5 m/s'),
            (67, 70, 'opponent_tip_pos', 'm'), (70, 73, 'opponent_tip_vel', '/ 5 m/s'),
            (73, 76, 'public_goal', 'one-hot over %s; zeros = any region scores' % (REGIONS,)),
            (76, 77, 'remaining_time', '1 - elapsed / bout length'),
            (77, 80, 'own_blade_clearance', 'min(distance of own whole blade to each opponent region, 1) m; <= 0 inside'),
            (80, 83, 'opponent_blade_clearance', 'same for the opponent blade and own regions'),
            (83, 85, 'task_flags', '[own hits count, opponent hits count]; 1,1 except in A2 defence drills'),
            (85, 87, 'score', '[own, opponent] points so far'),
            (87, 89, 'can_score', '[own, opponent] 1 if an entry would score now, 0 while re-arming'),
            (89, 91, 'rearm_progress', '[own, opponent] 1 when armed, else fraction of the %d ms clear time done (0 while not clear)' % REARM_TICKS)]
    public = {int(i): k for k, i in enumerate(PUBLIC_OBS)}
    return [{'start': a, 'stop': b, 'name': n, 'definition': d, 'public_start': public.get(a)} for a, b, n, d in rows]


def _bench(scene_dir, episodes, seed, episode_s, noise, match=False, contact=None):
    """Random smooth-velocity episodes: outcome/fault rates and speed."""
    import time
    from collections import Counter
    env = A2Duel(scene_dir, A2Config(episode_s=episode_s, match=match, blade_contact_solref=contact_solref(contact)))
    rng, counts, ticks, start = np.random.default_rng(seed), Counter(), 0, time.time()
    for episode in range(episodes):
        env.reset()
        a, done = rng.uniform(-1, 1, (2, 7))*noise, False
        while not done:
            a = np.clip(.9*a+.45*noise*rng.normal(size=(2, 7)), -1, 1)
            _, _, done, info = env.step({'a1': a[0], 'a2': a[1]})
        counts[info['status'] if 'fault' not in info else info['status']+':'+info['fault'][0]] += 1
        for e in env.events:
            counts['match:'+e['kind']+':'+e.get('status', 'scored')] += 1
        for category, status, owners in info.get('fouls', ()):
            counts[f'foul:{category}:{status}'] += 1
        ticks += info['tick']
    wall = time.time()-start
    print(json.dumps({'episodes': episodes, 'noise': noise, 'outcomes': dict(counts),
                      'sim_s': ticks/1000, 'wall_s': wall, 'realtime_factor': ticks/1000/wall}))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='A2 scene tools')
    parser.add_argument('command', choices=('compile', 'bench'))
    parser.add_argument('--scene', default=str(ROOT/'outputs/a2_scene'))
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--episode-s', type=float, default=10.)
    parser.add_argument('--noise', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--match', action='store_true', help='bench: 30 s match rules instead of first touch')
    parser.add_argument('--contact', default='shared', help="bench: shared | c2 | a1c | 'timeconst,dampratio'")
    args = parser.parse_args()
    if args.command == 'compile':
        print(compile_scene(args.scene))
    else:
        _bench(args.scene, args.episodes, args.seed, args.episode_s, args.noise, args.match, args.contact)
