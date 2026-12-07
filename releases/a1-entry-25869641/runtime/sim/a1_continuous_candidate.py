"""Explicit complete-course candidate: original graph + 28/21 + safe prefixes.

This does not relabel the old environment or certify learned ability.  The
historical topology view is used only to bind the unchanged scripted reference
paths; actual rollouts and checkpoints carry the full new identity.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .a1_action21_recovery_candidate import make_graph_env as make_action21_env
from .a1_recovery_exit_candidate import BASE_IDS, BASE_SHA256, EXIT_ID, EXIT_NAME, _owned_wrappers
from .a1_graph_env import A1GraphEnv
from .a1_release import DEFAULT_PACKAGE
from .sword_arm_safety_cutoff import install_sword_arm_safety_cutoff
from .timed_training import CONTACT_REVIEW_PATH, load_timed_profile


ROOT = Path(__file__).resolve().parents[1]
VERSION = "complete_course_continuous_candidate_v1"
FACTORY = "sim.a1_continuous_candidate:make_graph_env"


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _reference_graph(env, *, required=True):
    # A1A2Duel intentionally keeps graph state private under ``graph`` and does
    # not forward node_names/catalog onto its mixed-controller top level.
    found=[item for item in _owned_wrappers(env) if isinstance(item,A1GraphEnv)]
    if len(found)!=(1 if required else 0):
        raise ValueError("Exactly one owned A1 graph is required, or zero for pureA2")
    if not required:
        return None
    if found[0].physics is not env.physics:
        raise ValueError("Reference graph does not own this environment's physics")
    return found[0]


def _historical_topology_snapshot(scene,package,actual,*,kind,graph_slot,common_preparation,exact_check):
    """Build a real old identity, without running its physics or deploying it.

    The handoff candidate intentionally used a diagnostic interaction base,
    not InteractionTrainingEnv. Its cached ``legacy`` dictionary therefore
    cannot impersonate the old complete-course binding. Obtain that binding
    from the real old factory and prove that its reference graph and compiled
    physical inputs are unchanged before exposing it as topology-only data.
    """
    from .timed_training import make_graph_env as make_historical_env
    from .sword_arm_safety_cutoff import _model_hash
    historical=make_historical_env(scene,package=package,kind=kind,graph_slot=graph_slot,
        common_preparation=common_preparation,exact_check=exact_check,timed_profile=CONTACT_REVIEW_PATH)
    try:
        snapshot=copy.deepcopy(historical.legacy_opportunity_identity)
        observed=actual.legacy_opportunity_identity
        for key in ("package_manifest_sha256","scene_files_sha256","baseline_scene_files_sha256",
                    "runtime_config","scoring","attack_patch","contact_candidate","mechanical_stop_policy"):
            if key in snapshot or key in observed:
                if key not in snapshot or key not in observed or snapshot[key]!=observed[key]:
                    raise ValueError("Historical topology physical input differs: "+key)
        old_model=_model_hash(historical.physics.scene.model)
        new_model=_model_hash(actual.physics.scene.model)
        if old_model!=new_model:
            raise ValueError("Historical topology compiled physical model differs")
        catalog_sha=None; has_graph=bool(tuple(actual.graph_slots))
        old_graph=_reference_graph(historical,required=has_graph)
        new_graph=_reference_graph(actual,required=has_graph)
        if has_graph:
            catalog_sha=_digest(new_graph.catalog)
            if (tuple(old_graph.node_names)!=tuple(new_graph.node_names)
                    or tuple(old_graph.action_names)!=tuple(new_graph.action_names)
                    or _digest(old_graph.catalog)!=catalog_sha):
                raise ValueError("Historical topology action references changed")
            validate_topology_extension(actual,historical=snapshot)
        return snapshot,dict(version="verified_real_legacy_topology_snapshot_v1",
            identity_sha256=_digest(snapshot),compiled_model_sha256=old_model,
            original_catalog_sha256=catalog_sha,
            old_environment_constructed=True,old_native_steps=0,old_native_resets=0,
            scope="historical_reference_binding_only_not_active_rules_control_or_recovery",
            current_environment_remains_distinct=True,old_dynamic_evidence_relabelled=False)
    finally:
        historical.close()


def _parent_idle_identity(env):
    """Read the genuine pre-extension snapshot, not a synthetic masked view."""
    # Action21 -> RecoveryExit -> IdleLearning. RecoveryExit recorded this
    # before enabling exactly28, and validates its other underlying fields.
    exit_env = vars(env).get("env")
    value = vars(exit_env).get("_old_identity") if exit_env is not None else None
    if not isinstance(value, dict) or value.get("factory") != "sim.a1_idle_recovery_training:make_graph_env":
        raise ValueError("The genuine pre-action28 idle identity is required")
    return copy.deepcopy(value)


def validate_topology_extension(env, actual=None, *, historical=None):
    """Adding28 may not remove or reinterpret any old opponent reference edge."""
    actual = env.identity() if actual is None else actual
    historical = copy.deepcopy(env.legacy_opportunity_identity if historical is None else historical)
    if not isinstance(historical, dict) or not isinstance(actual, dict):
        raise ValueError("Explicit historical and active topology identities required")
    if not tuple(env.graph_slots):
        extension = actual.get("recovery_exit_subset_candidate", {})
        if extension.get("graph_mask_only") is not False or extension.get("applied_graph_slots") != []:
            raise ValueError("PureA2 must not acquire a discrete action extension")
        return dict(original_edges_removed=[], added_action_id=None,
            continuous_A2_interface_unchanged=True, old_reference_topology_only=True,
            old_native_evidence_relabelled=False, active_identity_remains_distinct=True)
    for key in ("action_names", "node_names", "package_manifest_sha256"):
        if key not in historical or historical[key] != actual.get(key):
            raise ValueError("Continuous candidate changed historical topology: "+key)
    old = historical.get("action_subset", {})
    new = actual.get("action_subset", {})
    if (old.get("subset_sha256") != BASE_SHA256
            or tuple(old.get("enabled_action_ids", ())) != BASE_IDS
            or sorted(new.get("enabled_action_ids", ())) != sorted((*BASE_IDS, EXIT_ID))
            or set(new.get("effective_action_ids", ())) != set(old.get("effective_action_ids", ())) | {EXIT_ID}):
        raise ValueError("Continuous candidate must only add existing action28 to the old subset")
    extension = actual.get("recovery_exit_subset_candidate", {})
    if (extension.get("enabled_additional_action_id") != EXIT_ID
            or extension.get("action_name") != EXIT_NAME
            or extension.get("automatic_selection") is not False
            or actual.get("action21_recovery_candidate", {}).get("additional_recoverable_action_id") != 21):
        raise ValueError("Explicit unchanged-curve28 and policy-selected21 bindings required")
    return dict(original_enabled_action_ids=list(BASE_IDS), added_action_id=EXIT_ID,
        original_edges_removed=[], old_reference_topology_only=True,
        old_native_evidence_relabelled=False, active_identity_remains_distinct=True)


class ContinuousCandidateEnv:
    def __init__(self, env, guard, *, historical_topology=None, topology_proof=None):
        self.env, self.guard = env, guard
        self.sword_arm_safety_policy = guard
        self._source_bytes = Path(__file__).read_bytes()
        self._parent_identity = _parent_idle_identity(env)
        self._legacy_topology=copy.deepcopy(env.legacy_opportunity_identity if historical_topology is None else historical_topology)
        self._topology_proof=copy.deepcopy(topology_proof)
        self._extension = validate_topology_extension(env,historical=self._legacy_topology)
        self._check_guard()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def _check_guard(self):
        if getattr(self.env.physics, "sword_arm_safety_policy", None) is not self.guard:
            raise ValueError("Continuous candidate requires its actual installed safety guard")
        if Path(__file__).read_bytes() != self._source_bytes:
            raise ValueError("Continuous candidate adapter changed after construction")
        self.guard.validate_source()

    @property
    def parent_idle_environment_identity(self):
        self._check_guard()
        return copy.deepcopy(self._parent_identity)

    @property
    def legacy_opportunity_identity(self):
        return copy.deepcopy(self._legacy_topology)

    def identity(self):
        self._check_guard()
        result = copy.deepcopy(self.env.identity())
        validate_topology_extension(self.env,result,historical=self._legacy_topology)
        result.update(factory=FACTORY, execution_scope="bounded_continuous_candidate",
            sword_arm_safety_policy=self.guard.identity(),
            continuous_candidate=dict(version=VERSION,
                implementation_sha256=hashlib.sha256(self._source_bytes).hexdigest(),
                complete_course_categories=["selfplay", "credible_threat", "passive"],
                topology_extension=copy.deepcopy(self._extension),
                historical_topology_binding=copy.deepcopy(self._topology_proof),
                exact_resume="identical_new_source_environment_encoder_course_and_schedule_only",
                old_checkpoint_exact_resume=False, automatic_recovery=False,
                formal_comparison_admitted=False, learned_capability_certified=False))
        return result

    @property
    def contract_identity(self):
        return self.identity()

    def reset(self, **kwargs):
        self._check_guard()
        result = self.env.reset(**kwargs)
        self._check_guard()
        return result

    def step(self, actions):
        # Source/model lifecycle checks stay at reset and identity validation;
        # no per-20ms file hashing or model traversal is introduced here.
        return self.env.step(actions)

    def close(self):
        return self.env.close()


def make_graph_env(scene, package=DEFAULT_PACKAGE, *, episode_s=None,
                   common_preparation=True, timed_profile=CONTACT_REVIEW_PATH,
                   kind="graph", graph_slot="a1", exact_check=False,
                   shared_limit_profile=None, **unsupported):
    profile = load_timed_profile(timed_profile)
    if profile.identity() != load_timed_profile(CONTACT_REVIEW_PATH).identity():
        raise ValueError("Continuous candidate requires the exact30s shared contact-review score source")
    if episode_s not in (None, 30.) or shared_limit_profile is not None or unsupported:
        raise ValueError("Continuous candidate cannot override its bound horizon/control/physics")
    env = make_action21_env(scene, package=package, episode_s=episode_s,
        common_preparation=common_preparation, timed_profile=timed_profile,
        kind=kind, graph_slot=graph_slot, exact_check=exact_check)
    try:
        historical,proof=_historical_topology_snapshot(scene,package,env,kind=kind,graph_slot=graph_slot,
            common_preparation=common_preparation,exact_check=exact_check)
        guard = install_sword_arm_safety_cutoff(env.physics)
        return ContinuousCandidateEnv(env,guard,historical_topology=historical,topology_proof=proof)
    except BaseException:
        env.close()
        raise
