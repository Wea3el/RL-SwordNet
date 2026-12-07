"""Development-only A1 graph self-play on the current shared duel physics.

The immutable release is a *candidate* material graph, not a blanket motion
certificate.  This adapter makes it executable for bounded integration tests;
it does not change that status.  Unlike A2's incremental action generator it
feeds the exact packaged C2 references to the same position servo.  No leash,
clipping, inferred bridge, action-name reward or mid-skill interruption is
introduced.  Final A1/A2 control-contract compatibility remains a separate gate.
An explicit recovery profile can append a policy-selected reversal only after
the original reference has ended; this candidate is not an automatic escape.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np

from . import a2_env
from .a1_release import DEFAULT_PACKAGE, load_release
from .a1_release_case import _physical_binding
from .joint_constraints import JOINT_NAMES, load_joint_constraints, model_joint_ranges_rad
from .training_contacts import TrainingEnvironmentError
from .contact_profile import ContactProfile, load_contact_profile

ROOT = Path(__file__).resolve().parents[1]
SLOTS = a2_env.SLOTS
SELECTED_RELEASE_SHA256 = '1dc6b4f2d68d998523d668bf999877a0e9a1798505e8a4f2667439b975b57e9a'
STATUS = 'development_graph_integration_not_training_admission'
SCENE_BINDING = 'a1_graph_scene.json'
ACTUAL_LIMIT_TOL_RAD = 1e-6
DECISION_DT = .02
IDENTITY_SOURCE_FILES = (
    'sim/a1_graph_env.py', 'sim/a2_env.py', 'sim/feedback_policy.py',
    'sim/manual_duel.py', 'sim/fencing_rules.py', 'sim/training_contacts.py',
    'sim/motion_spline.py', 'sim/joint_constraints.py', 'sim/triangle_task.py',
)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _selected_release(package):
    """Only the reviewed release, including an exact copied package, is accepted."""
    release = load_release(package)
    if _sha(release.manifest_bytes) != SELECTED_RELEASE_SHA256:
        raise ValueError('Unselected A1 package: review a new version explicitly')
    runtime = a2_env._runtime_cfg()
    binding = _physical_binding(release, runtime)
    if not binding.get('physical_contract_bound'):
        raise ValueError('A selected package must bind current physical sources')
    manifest, files = release.manifest, dict(release.file_bytes)
    catalog = json.loads(files[manifest['catalog_file']])
    physical = json.loads(files[manifest['physical_contract_file']])
    return release, catalog, physical, binding


def _new_output(output):
    path = Path(output).resolve()
    if path.exists():
        raise FileExistsError('Scene output must be new; existing evidence is never overwritten')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _scene_record(scene_dir, release):
    return dict(schema_version=1, status=STATUS,
                package_manifest_sha256=_sha(release.manifest_bytes),
                files_sha256={name: _sha((scene_dir / name).read_bytes())
                              for name in ('scene.mjb', 'scene_meta.json')})


def _write_binding(scene_dir, release):
    (scene_dir / SCENE_BINDING).write_text(
        json.dumps(_scene_record(scene_dir, release), indent=2) + '\n', encoding='utf-8')


def compile_scene(output, package=DEFAULT_PACKAGE):
    """Compile once on a compute node; never overwrite an earlier scene/evidence."""
    release, _, _, _ = _selected_release(package)
    output = _new_output(output)
    a2_env.compile_scene(output)
    _write_binding(output, release)
    # Loading validates joint order/ranges, caps, scoring and source identities.
    A1GraphEnv(output, package=package)
    return output


def bind_scene(source, output, package=DEFAULT_PACKAGE):
    """Validate a copied current A2 scene in a NEW A1 directory; no native steps.

    Useful when the expensive mesh compilation has already been performed.
    Failure leaves the new directory as diagnostic evidence and never alters
    the source.  A binding does not certify that any graph interaction works.
    """
    release, _, _, _ = _selected_release(package)
    source, output = Path(source).resolve(), _new_output(output)
    if not (source / 'scene.mjb').is_file() or not (source / 'scene_meta.json').is_file():
        raise ValueError('Source must contain the compiled scene and metadata')
    output.mkdir()
    for name in ('scene.mjb', 'scene_meta.json', 'scene.xml'):
        if (source / name).is_file():
            shutil.copyfile(source / name, output / name)
    _write_binding(output, release)
    A1GraphEnv(output, package=package)
    return output


def _read_binding(scene_dir, release):
    path = scene_dir / SCENE_BINDING
    if not path.is_file():
        raise ValueError('Unbound scene: use a1_graph_env compile or bind into a new directory')
    record = _json(path)
    if record != _scene_record(scene_dir, release):
        raise ValueError('Scene binding mismatch: scene, metadata or selected package changed')
    return record


def _validate_model(physics, catalog, physical):
    """Reject stale source claims and enforce the actual compiled basic contract."""
    m, meta = physics.scene.model, physics.meta
    if meta['runtime_config'] != physical['runtime_config']:
        raise ValueError('Compiled runtime differs from selected physical contract')
    if meta['source_hashes'] != physical['model_source_sha256']:
        raise ValueError('Compiled model source fingerprints differ from selected package')
    expected_scoring = {k: catalog['scoring'][k] for k in ('base_distance', 'regions')}
    if meta['scoring'] != expected_scoring:
        raise ValueError('Compiled scoring differs from the selected three-region geometry')
    expected_guard = np.array(catalog['guards'][catalog['initial_guard']]['qpos_rad'])
    if not np.array_equal(physics.guard, expected_guard):
        raise ValueError('Compiled initial guard differs from selected graph')
    ranges = model_joint_ranges_rad(load_joint_constraints())
    caps = np.array(physical['torque_caps_nm'], float)
    if (m.nq, m.nv, m.nu, m.njnt) != (14, 14, 14, 14):
        raise ValueError('Two fixed seven-joint arms required')
    for slot in SLOTS:
        a = physics.scene.agents[slot]
        for index, name in enumerate(JOINT_NAMES):
            joint = m.joint(f'{slot}_{name}')
            aid = int(a['actuator_ids'][index])
            jid = int(joint.id)
            if (int(a['qpos_ids'][index]) != int(m.jnt_qposadr[jid])
                    or int(a['dof_ids'][index]) != int(m.jnt_dofadr[jid])
                    or int(m.actuator_trnid[aid, 0]) != jid):
                raise ValueError('Compiled joint/actuator ordering mismatch')
            if not m.jnt_limited[jid] or not np.array_equal(m.jnt_range[jid], ranges[index]):
                raise ValueError('Compiled confirmed joint range mismatch')
            if (not m.actuator_ctrllimited[aid]
                    or not np.array_equal(m.actuator_ctrlrange[aid], ranges[index])
                    or not m.actuator_forcelimited[aid]
                    or not np.array_equal(m.actuator_forcerange[aid], [-caps[index], caps[index]])):
                raise ValueError('Compiled actuator limits/caps mismatch')
    return ranges


def _apply_contact_candidate(physics, contact_profile):
    """Explicit post-validation transform; the original package certifies only baseline inputs."""
    if contact_profile is None:
        return None
    profile = contact_profile if isinstance(contact_profile, ContactProfile) else load_contact_profile(contact_profile)
    return profile.apply_to_model(physics.scene.model, physics.scene.data)


class _GraphPhysics(a2_env.A2Duel):
    """Reuse the referee/native loop, replace only the command generator."""

    def _govern(self, slot, ignored_action):
        e = self.executors[slot]
        a, d = self.scene.agents[slot], self.scene.data
        now = float(d.time)
        e.observe(now, d.qpos[a['qpos_ids']], d.qvel[a['dof_ids']])
        self.q_ref[slot] = e.target(now)
        self.governed[slot] = np.zeros(7, bool)
        return None

    def _faults(self):
        faults = super()._faults()
        m, d = self.scene.model, self.scene.data
        for slot in SLOTS:
            a = self.scene.agents[slot]
            ids = np.array([m.joint(f'{slot}_{j}').id for j in JOINT_NAMES])
            q, bounds = d.qpos[a['qpos_ids']], m.jnt_range[ids]
            if np.any(q < bounds[:, 0] - ACTUAL_LIMIT_TOL_RAD) \
                    or np.any(q > bounds[:, 1] + ACTUAL_LIMIT_TOL_RAD):
                faults.append(f'actual_confirmed_joint_limit_exceeded:{slot}')
        return faults


class A1GraphEnv:
    """Masked discrete graph control for BOTH self-play slots, at 20 ms.

    ``reset(goal=None, initial_nodes=None)`` returns a per-slot observation.
    ``step({a1: int, a2: int})`` returns ``obs, rewards, done, info``.
    ID 0 means wait/continue. A nonzero unavailable ID is a caller error, not a
    simulated foul, and never queues a future action. Outcomes alone determine
    reward. Numerical/evidence/strict-limit faults are invalid, not draws.
    """
    development_only = True
    public_size = a2_env.OBS_DIM
    decision_dt = DECISION_DT

    def __init__(self, scene_dir, package=DEFAULT_PACKAGE, episode_s=30., exact_check=False,
                 contact_profile=None, mechanical_stop_policy=None, recovery_profile=None):
        if isinstance(episode_s, bool) or not np.isfinite(episode_s) or episode_s <= 0:
            raise ValueError('episode_s must be a finite positive duration')
        if not np.isclose(episode_s / DECISION_DT, round(episode_s / DECISION_DT), rtol=0., atol=1e-8):
            raise ValueError('episode_s must be an integer number of 20 ms decision periods')
        self.scene_dir = Path(scene_dir).resolve()
        self.release, self.catalog, physical, binding = _selected_release(package)
        record = _read_binding(self.scene_dir, self.release)
        self.physics = _GraphPhysics(self.scene_dir, a2_env.A2Config(
            episode_s=float(episode_s), exact_check=bool(exact_check),
            # No extra A2 interior erosion is imposed on exact release curves.
            joint_margin_rad=(0.,) * 7))
        _validate_model(self.physics, self.catalog, physical)
        self.contact_application = _apply_contact_candidate(self.physics, contact_profile)
        self.mechanical_stop_policy = None
        if mechanical_stop_policy is not None:
            from .mechanical_stop import MechanicalStopPolicy, load_mechanical_stop_policy
            self.mechanical_stop_policy = (mechanical_stop_policy
                if isinstance(mechanical_stop_policy, MechanicalStopPolicy)
                else load_mechanical_stop_policy(mechanical_stop_policy))
            self.mechanical_stop_policy.validate_source()
        self.physics.mechanical_stop_policy = self.mechanical_stop_policy
        self.action_names = self.release.action_names
        from .a1_recovery import (GRAPH_OBSERVATION_VERSION, LEGACY_GRAPH_OBSERVATION_VERSION,
                                  RECOVER_ACTION_NAME, RecoveryProfile, load_recovery_profile)
        self.recovery_profile = None
        self.recover_action_id = None
        self.graph_observation_version = LEGACY_GRAPH_OBSERVATION_VERSION
        recovery_certificate = None
        if recovery_profile is not None:
            self.recovery_profile = (recovery_profile if isinstance(recovery_profile, RecoveryProfile)
                                     else load_recovery_profile(recovery_profile))
            self.recovery_profile.validate_source()
            cfg = self.recovery_profile.identity()['configuration']
            if (_sha(self.release.manifest_bytes) != cfg['baseline_manifest_sha256']
                    or len(self.action_names) != cfg['action_id']
                    or any(self.action_names[i] != name for i, name in zip(
                        cfg['eligible_original_action_ids'], cfg['eligible_original_action_names']))):
                raise ValueError('Recovery candidate must bind the exact original action numbering')
            reference = self.release.new_executor()
            recovery_certificate = self.recovery_profile.certify(reference.actions, reference.nodes)
            self.recover_action_id = len(self.action_names)
            self.action_names = (*self.action_names, RECOVER_ACTION_NAME)
            self.graph_observation_version = GRAPH_OBSERVATION_VERSION
        self.node_names = tuple(self.catalog['guards'])
        self.action_count, self.node_count = len(self.action_names), len(self.node_names)
        self._action_ids = {n: i for i, n in enumerate(self.action_names)}
        self._node_ids = {n: i for i, n in enumerate(self.node_names)}
        self._identity = dict(
            schema_version=1, status=STATUS, development_only=True,
            admitted_to_training=False, package_manifest_sha256=_sha(self.release.manifest_bytes),
            scene_files_sha256=record['files_sha256'], physical_source_binding=binding,
            implementation_sha256={name: _sha((ROOT / name).read_bytes()) for name in IDENTITY_SOURCE_FILES},
            runtime_config=copy.deepcopy(physical['runtime_config']),
            scoring=copy.deepcopy(self.physics.meta['scoring']),
            action_names=list(self.action_names), node_names=list(self.node_names),
            public_observation_size=self.public_size,
            control=dict(generator='exact_release_C2_reference_without_leash_or_clipping',
                         servo='sim.manual_duel.position_control', control_period_s=.01,
                         decision_period_s=DECISION_DT, actual_limit_tolerance_rad=ACTUAL_LIMIT_TOL_RAD,
                         ready_position_error_rad=.05, ready_speed_rad_s=.10, ready_dwell_s=.10,
                         busy_action='only_ID_0_continue_no_queue_no_interrupt',
                         public_last_action='decision_reference_delta_divided_by_0.04rad',
                         public_governed_axes='zeros_no_governor',
                         final_A2_control_compatibility_validated=False),
            reward='unchanged_shared_physical_settlement_only_no_action_name_bonus',
            episode_s=float(episode_s))
        if self.recovery_profile is not None:
            self._identity.update(recovery_profile=self.recovery_profile.identity(),
                recovery_reference_certificates=copy.deepcopy(recovery_certificate),
                graph_observation_version=self.graph_observation_version,
                graph_observation_extra_fields=['reference_finished', 'recovery_available', 'recovering'],
                graph_action_schema='original_0_to_34_plus_explicit_recover_35_v2')
            self._identity['control'].update(
                busy_action='WAIT_or_explicit_whitelisted_recovery_only_after_reference_end_actual_unstable',
                recovery='policy_selected_original_C2_reverse_same_duration_actual_start_dwell_required',
                automatic_recovery=False)
        if self.mechanical_stop_policy is not None:
            self._identity.update(mechanical_stop_policy=self.mechanical_stop_policy.identity(),
                reward='shared_physical_outcomes_plus_explicit_common_mechanical_safety_cost',
                mechanical_stop_source_sha256=_sha((ROOT / 'sim/mechanical_stop.py').read_bytes()))
        if self.contact_application is not None:
            self._identity.update(
                baseline_scene_files_sha256=copy.deepcopy(record['files_sha256']),
                physical_source_binding_scope='baseline inputs only; candidate transform is not certified by original package',
                contact_candidate=copy.deepcopy(self.contact_application.identity),
                contact_transform_source_sha256={
                    'sim/contact_profile.py': _sha((ROOT / 'sim/contact_profile.py').read_bytes())})
        self.physics.done = True
        self.executors = {}

    @property
    def contract_identity(self):
        return copy.deepcopy(self._identity)

    def identity(self):
        return self.contract_identity

    @property
    def scene(self):
        return self.physics.scene

    def _observe_executors(self):
        d = self.scene.data
        for slot, e in self.executors.items():
            a = self.scene.agents[slot]
            e.observe(float(d.time), d.qpos[a['qpos_ids']], d.qvel[a['dof_ids']])

    def _install_recovery_executors(self):
        """Bind fresh executors, also after an explicit t=0 attack-patch rebuild.

        This changes executor capability only. It never changes native q/qvel,
        references, caps, scoring, readiness, or invokes the recovery action.
        """
        if self.recovery_profile is None:
            return
        self.recovery_profile.validate_source()
        certificates = [e.enable_recovery(self.recovery_profile) for e in self.executors.values()]
        if not certificates or any(value != certificates[0] for value in certificates[1:]):
            raise ValueError('Shared graph recovery requires identical reference contracts in both slots')
        self._identity['recovery_reference_certificates'] = copy.deepcopy(certificates[0])

    def action_mask(self, slot):
        e = self.executors[slot]
        mask = np.zeros(self.action_count, dtype=bool)
        mask[0] = True
        for name in e.available():
            mask[self._action_ids[name]] = True
        return mask

    def observe(self, slot):
        e = self.executors[slot]
        active = e.active
        started = e.recovery_started_s if e.recovering else e.started_s
        progress = (0. if active is None else min(1., max(0.,
                    (float(self.scene.data.time) - started) / e.actions[active].curve.duration_s)))
        value = dict(public=self.physics.observe(slot), node_idx=self._node_ids[e.node],
                    action_idx=(self.recover_action_id if e.recovering else
                                0 if active is None else self._action_ids[active]),
                    progress=float(progress), ready=bool(e.ready), mask=self.action_mask(slot),
                    time_s=float(self.scene.data.time))
        if self.recovery_profile is not None:
            value.update(graph_observation_version=self.graph_observation_version,
                reference_finished=bool(e.reference_finished),
                recovery_available=bool(e.recovery_available), recovering=bool(e.recovering))
        return value

    def reset(self, goal=None, initial_nodes=None):
        if self.recovery_profile is not None:
            self.recovery_profile.validate_source()
        if self.mechanical_stop_policy is not None:
            self.mechanical_stop_policy.validate_source()
        if self.contact_application is not None:
            self.contact_application.verify(self.scene.model)
        # Rechecking detects a package mutation between episodes.
        self.release._assert_current()
        if initial_nodes is None:
            initial_nodes = {s: self.catalog['initial_guard'] for s in SLOTS}
        if not isinstance(initial_nodes, dict) or set(initial_nodes) != set(SLOTS):
            raise ValueError('initial_nodes must explicitly name exactly a1 and a2')
        new = {s: self.release.new_executor(initial_nodes[s]) for s in SLOTS}
        # A2 reset does one native data reset and screens the common keyframe.
        # Alternate explicit nodes replace q only during THIS episode reset,
        # then get their own native contact/target-overlap screening.
        self.executors = new
        self.physics.executors = new
        self._install_recovery_executors()
        self.physics.reset(goal=goal)
        d = self.scene.data
        for slot, e in new.items():
            a = self.scene.agents[slot]
            d.qpos[a['qpos_ids']] = e.initial_q
            d.qvel[a['dof_ids']] = 0.
            self.physics.q_ref[slot] = e.initial_q
        self.physics._control()
        blades = self.physics._blades()
        self.physics.scorer = a2_env.SweptRegionScorer(
            self.physics.region_centers, self.physics.region_radius, self.physics.blade_r)
        self.physics.scorer.start(blades)
        self.physics.monitor = self.physics._new_contact_monitor()
        self.physics._reset_interaction_candidate()
        if self.physics.cfg.exact_check:
            self.physics._exact_start()
        faults = self.physics._faults()
        if self.physics.scorer.initial_overlap:
            faults.append('initial_blade_target_overlap')
        if d.ncon:
            faults.append('initial_contact')
        if faults:
            self.physics.done = True
            raise TrainingEnvironmentError({'status': 'reset_error', 'faults': faults})
        self._observe_executors()
        if self.contact_application is not None:
            self.contact_application.verify(self.scene.model)
        return {s: self.observe(s) for s in SLOTS}

    def step(self, actions):
        if self.physics.done:
            raise RuntimeError('reset() required')
        if not isinstance(actions, dict) or set(actions) != set(SLOTS):
            raise ValueError('Provide one integer action for each slot')
        self._observe_executors()
        # Validate BOTH slots before mutating either executor.
        for slot, action in actions.items():
            if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) \
                    or not 0 <= action < self.action_count:
                raise ValueError('Discrete action must be an in-range integer')
            if not self.action_mask(slot)[action]:
                raise ValueError(f'Unavailable {slot} action: no queue, bridge or interrupt is allowed')
        for slot, action in actions.items():
            if action:
                self.executors[slot].request(self.action_names[action], float(self.scene.data.time))
        before = {s: self.physics.q_ref[s].copy() for s in SLOTS}
        _, rewards, done, info = self.physics.step({s: np.zeros(7) for s in SLOTS})
        # These seven public values describe own accepted reference motion,
        # never either slot's skill identity. Raw C2 targets remain unchanged.
        self.physics.last_action = {s: (self.physics.q_ref[s] - before[s]) / .04 for s in SLOTS}
        info = dict(info, development_only=True, invalid=info['status'] == 'invalid')
        if info['invalid']:
            return None, rewards, done, info
        self._observe_executors()
        return {s: self.observe(s) for s in SLOTS}, rewards, done, info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('compile', 'bind', 'inspect'))
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--package', type=Path, default=DEFAULT_PACKAGE)
    args = parser.parse_args(argv)
    if args.command == 'compile':
        print(compile_scene(args.scene, args.package))
    elif args.command == 'bind':
        if args.source is None:
            parser.error('bind requires --source (existing compiled A2 scene)')
        print(bind_scene(args.source, args.scene, args.package))
    else:
        print(json.dumps(A1GraphEnv(args.scene, package=args.package).identity(), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
