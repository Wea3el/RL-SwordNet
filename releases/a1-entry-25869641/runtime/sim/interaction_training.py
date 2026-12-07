"""This round's explicitly authorized shared research-training deployment.

The three policy definitions retain their candidate/offline provenance. This
module changes only their deployment scope and identity: it reuses the existing
diagnostic factory and native loop, not a new model, controller or reward rule.
Research authorization is neither final-match adoption nor learned capability.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import numbers
from pathlib import Path, PurePosixPath

from .a1_common_preparation import CommonPreparationEnv
from .a1_release import DEFAULT_PACKAGE
from .interaction_candidate_env import InteractionPolicies, make_interaction_candidate_env
from .mechanical_stop import MechanicalStopPolicy, load_mechanical_stop_policy


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT/"config/shared_interaction_training_v1.json"
RECOVERY_TRAINING_PATH = ROOT/"config/shared_interaction_recovery_training_v2.json"
FACTORY = "sim.interaction_training:make_graph_env"
VERSION = "shared_interaction_research_training_v1"
RECOVERY_VERSION = "shared_interaction_recovery_research_training_v2"
REWARD_CONTRACT = "shared_physical_reward_contract_v2_interaction"
_BINDINGS = {
    "validity": ("config/weapon_contact_validity_candidate_v1.json",
        "1c067298e2b7b3b51308e3ad41fb95219cfc8f4d54da2c5debcd78da1a51e5f5"),
    "manifold": ("config/contact_manifold_candidate_v1.json",
        "af182179d19fa3ab8b58422108aa2aadd6c10f7300b93c5658966ed9015180da"),
    "same_tick_mechanical": ("config/shared_tick_mechanical_candidate_v1.json",
        "9954e0c4eb64e12d7af581d5173f0aade2a13bf4ea3764dc1cbd99d8d26a0279"),
}
_CONTRACT = dict(schema_version=1, name=VERSION, research_training_authorized=True,
    authorization_scope="this_round_research_training_only", final_competition_rules_adopted=False,
    learned_capability_certified=False, reward_contract=REWARD_CONTRACT, episode_s=60.,
    physical_slots=["a1", "a2"], supported_kinds=["graph", "mixed", "a2"], shared_observation_size=83,
    physics_control_poses_and_action_rewards="unchanged",
    policies={key: dict(path=path, sha256=digest) for key, (path, digest) in _BINDINGS.items()})
_IMPLEMENTATIONS = (
    "sim/interaction_training.py", "sim/interaction_candidate_env.py",
    "sim/weapon_contact_validity.py", "sim/contact_manifold_policy.py",
    "sim/shared_tick_mechanical_candidate.py", "sim/training_contacts.py",
    "sim/foul_attribution.py", "sim/mechanical_stop.py",
)
_RECOVERY_BINDINGS = {
    **_BINDINGS,
    "validity": ("config/sampled_weapon_validity_candidate_v2.json",
        "20debd0314201efdf132bd4062e2268251b49d5e3144dba08bc738d7fd933e8d"),
    "a1_recovery": ("config/a1_explicit_recovery_candidate_v1.json",
        "745819168026ce0ba7bfcff88dacf02d0455bb8a0652babdd30482e7f3d4671b"),
}
_RECOVERY_CONTRACT = {
    **_CONTRACT, "schema_version": 2, "name": RECOVERY_VERSION,
    "authorization_scope": "this_round_research_training_and_bounded_native_validation_only",
    "physics_control_poses_and_action_rewards": "unchanged_except_explicit_A1_recovery_selector",
    "policies": {key: dict(path=path, sha256=digest)
                 for key, (path, digest) in _RECOVERY_BINDINGS.items()},
}
_RECOVERY_IMPLEMENTATIONS = _IMPLEMENTATIONS + (
    "sim/sampled_weapon_validity_candidate.py", "sim/weapon_solid_evidence.py", "sim/duel_scene.py",
    "sim/a1_recovery.py", "sim/feedback_policy.py", "sim/a1_graph_env.py",
    "sim/a1_attack_patch.py", "sim/a1_action_subset.py", "sim/a1_graph_policy.py",
    "sim/a1_a2_duel.py", "sim/a2_env.py", "sim/a2_contact_env.py",
    "sim/a1_common_preparation.py", "sim/contact_profile.py", "sim/a1_reward_contract.py",
    "sim/motion_spline.py", "sim/joint_constraints.py", "sim/manual_duel.py",
    "sim/fencing_rules.py", "sim/triangle_task.py", "sim/a1_release.py", "sim/a1_release_case.py",
)


def _profile_spec(cfg):
    if cfg.get("schema_version") == 2:
        return _RECOVERY_CONTRACT, _RECOVERY_BINDINGS, _RECOVERY_IMPLEMENTATIONS
    return _CONTRACT, _BINDINGS, _IMPLEMENTATIONS


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _root_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Policy path must be a nonempty ROOT-relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in (".", "..") for part in value.split("/")):
        raise ValueError("Absolute or traversing policy path is forbidden")
    result = (ROOT/path).resolve()
    if not result.is_relative_to(ROOT.resolve()):
        raise ValueError("Policy path escapes ROOT")
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate interaction-profile field: "+key)
        result[key] = value
    return result


def _parse(source):
    cfg = json.loads(source, object_pairs_hook=_unique_object,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite profile value: "+value)))
    if not isinstance(cfg, dict):
        raise ValueError("Exact authorized interaction-profile fields required")
    contract, bindings, _ = _profile_spec(cfg)
    if set(cfg) != set(contract):
        raise ValueError("Exact authorized interaction-profile fields required")
    for key in ("schema_version", "shared_observation_size"):
        if type(cfg[key]) is not int:
            raise ValueError("Profile integer field must not be Boolean")
    for key in ("research_training_authorized", "final_competition_rules_adopted", "learned_capability_certified"):
        if type(cfg[key]) is not bool:
            raise ValueError("Profile authorization fields must be Boolean")
    if type(cfg["episode_s"]) not in (int, float):
        raise ValueError("Profile episode duration must be numeric")
    if not isinstance(cfg["policies"], dict) or set(cfg["policies"]) != set(bindings):
        raise ValueError("All selected shared policy bindings are required")
    for value in cfg["policies"].values():
        if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
            raise ValueError("Exact policy path/hash binding required")
        _root_path(value["path"])
    if cfg != contract:
        raise ValueError("Only the explicitly authorized fixed shared-interaction profile is supported")
    return cfg


@dataclass(frozen=True)
class InteractionTrainingProfile:
    source_path: Path
    source_bytes: bytes
    source_sha256: str
    implementation_sources: tuple

    @property
    def uses_explicit_recovery(self):
        return _parse(self.source_bytes)["schema_version"] == 2

    @property
    def validity_kind(self):
        return "sampled_v2" if self.uses_explicit_recovery else "legacy_v1"

    def candidate_options(self, kind="graph"):
        """Exact selected definitions for the shared factory/readiness builders.

        No caller path can override a selected subpolicy. Pure continuous A2
        receives the same contact convention but never A1's discrete recovery.
        """
        self.validate_source()
        if kind not in ("graph", "mixed", "a2"):
            raise ValueError("Explicit supported shared policy kind required")
        result = dict(validity_path=self.policy_path("validity"),
                      manifold_path=self.policy_path("manifold"),
                      events_path=self.policy_path("same_tick_mechanical"))
        if self.uses_explicit_recovery:
            result["validity_kind"] = self.validity_kind
            if kind != "a2":
                result["recovery_profile"] = self.policy_path("a1_recovery")
        return result

    def identity(self):
        cfg = json.loads(self.source_bytes)
        value = dict(profile_version=cfg["name"], config_sha256=self.source_sha256,
            source_sha256=self.source_sha256, configuration=json.loads(self.source_bytes),
            implementation_sources=dict(self.implementation_sources), factory=FACTORY,
            research_training_authorized=True, authorization_scope=cfg["authorization_scope"],
            admitted_to_training=True, admitted_to_formal_comparison=False,
            final_competition_rules_adopted=False, learned_capability_certified=False,
            reward_contract=REWARD_CONTRACT,
            subpolicy_offline_labels="historical definitions; deployment authorization recorded separately")
        if self.uses_explicit_recovery:
            from .a1_recovery import load_recovery_profile
            value.update(validity_kind=self.validity_kind,
                a1_recovery=load_recovery_profile(self.policy_path("a1_recovery")).identity(),
                graph_observation_version="own_graph_explicit_recovery_v2",
                graph_action_count=36, graph_feature_count=175,
                continuous_public_observation_size=83, continuous_action_size=7,
                cluster_readiness_established=False, learned_recovery_demonstrated=False,
                scope="this round research and bounded native loop only; not cluster readiness or final comparison")
        value["identity_sha256"] = _sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        return value

    def validate_source(self):
        if not isinstance(self.source_bytes, bytes):
            raise ValueError("Interaction training profile has malformed source bytes")
        cfg = _parse(self.source_bytes)
        _, bindings, implementations = _profile_spec(cfg)
        if (not isinstance(self.source_bytes, bytes) or _sha(self.source_bytes) != self.source_sha256
                or not isinstance(self.implementation_sources, tuple)
                or tuple(row[0] for row in self.implementation_sources) != implementations):
            raise ValueError("Interaction training profile has malformed source identity")
        if self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Interaction training profile changed after loading")
        for relative, digest in bindings.values():
            if _sha(_root_path(relative).read_bytes()) != digest:
                raise ValueError("Bound shared policy configuration changed: "+relative)
        for relative, digest in self.implementation_sources:
            if _sha(_root_path(relative).read_bytes()) != digest:
                raise ValueError("Interaction training implementation changed: "+relative)
        return self

    def policy_path(self, name):
        _, bindings, _ = _profile_spec(_parse(self.source_bytes))
        return _root_path(bindings[name][0])


def load_interaction_profile(path=DEFAULT_PATH):
    if isinstance(path, InteractionTrainingProfile):
        return path.validate_source()
    source_path = Path(path)
    source_path = (ROOT/source_path if not source_path.is_absolute() else source_path).resolve()
    source = source_path.read_bytes()
    _, _, implementations = _profile_spec(_parse(source))
    profile = InteractionTrainingProfile(source_path, source, _sha(source), tuple(
        (relative, _sha(_root_path(relative).read_bytes())) for relative in implementations))
    return profile.validate_source()


class _ResearchPolicies:
    """Per-environment deployment metadata around unchanged policy definitions."""
    version = VERSION
    research_training_authorized = True

    def __init__(self, definition, profile):
        self.definition, self.profile = definition, profile
        # The profile is immutable provenance, not changing per-step state.
        # Building it repeatedly reloads recovery configuration and hashes its
        # sources for every 20 ms info record. Validate once before taking a
        # private snapshot; lifecycle boundaries still validate live sources.
        self.validate_source()
        self._training_profile_identity = copy.deepcopy(profile.identity())
        self.version = self._training_profile_identity["profile_version"]
        self._authorization_scope = self._training_profile_identity["authorization_scope"]
        self._uses_explicit_recovery = profile.uses_explicit_recovery

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "definition"), name)

    @property
    def training_profile_identity(self):
        # Never expose the cached nested mappings/lists to mutable info copies.
        # This hot-path accessor does no I/O. reset(), identity(), and the
        # trainer's explicit before/after-rollout checks remain fail-closed.
        return copy.deepcopy(self._training_profile_identity)

    def identity(self):
        self.validate_source()
        result = self.definition.identity()
        result["definition_metadata"] = dict(version=result["version"],
            admitted_to_training=result["admitted_to_training"], scope=result["scope"])
        result.update(version=self.version, research_training_authorized=True, admitted_to_training=True,
            admitted_to_formal_comparison=False, authorization_scope=self._authorization_scope,
            final_competition_rules_adopted=False, learned_capability_certified=False,
            reward_contract=REWARD_CONTRACT, training_profile_identity=self.training_profile_identity,
            scope=("this round research training; unchanged common policy definitions"
                   if not self._uses_explicit_recovery else
                   "this round sampled-contact and explicit-recovery research; not final comparison or cluster readiness"))
        return result

    def validate_source(self):
        self.profile.validate_source()
        self.definition.validate_source()
        if self.research_training_authorized is not True:
            raise ValueError("Research deployment authorization marker changed")
        return self


def deployment_policies(profile, mechanical_stop_policy):
    """Build the exact selected deployment identity without a native scene.

    Readiness and delivery reviews reuse this selector instead of reconstructing
    a legacy validity guard from only three paths. No reset, simulation, policy
    inference or training admission receipt is performed here.
    """
    profile = load_interaction_profile(profile)
    mechanical = (mechanical_stop_policy if isinstance(mechanical_stop_policy, MechanicalStopPolicy)
                  else load_mechanical_stop_policy(mechanical_stop_policy))
    mechanical.validate_source()
    options = profile.candidate_options("a2")
    definition = InteractionPolicies(mechanical, **options)
    return _ResearchPolicies(definition, profile)


class InteractionTrainingEnv:
    """Research identity only; delegate observations/actions/physics unchanged."""
    decision_dt = .02

    def __init__(self, candidate, profile, *, kind, graph_slot, exact_check, common_preparation):
        self.env, self.profile, self.physics = candidate, profile, candidate.physics
        if candidate.physics.interaction_candidate is not candidate.policies:
            raise ValueError("Candidate policy instance mismatch before research deployment")
        self.policies = _ResearchPolicies(candidate.policies, profile)
        candidate.policies = self.policies
        self.physics.interaction_candidate = self.policies
        self.parameters = dict(kind=kind, graph_slot=graph_slot if kind == "mixed" else None,
            episode_s=60., exact_check=exact_check, common_preparation=common_preparation)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    @property
    def contract_identity(self):
        # A copied profile can live outside ROOT's execution-source closure.
        # Revalidate it before returning an environment compatibility identity.
        self.profile.validate_source()
        result = self.env.identity()
        result.update(interaction_profile=self.profile.identity(),
            interaction_candidate=self.policies.identity(),
            environment_purpose="authorized_shared_interaction_research_training",
            research_training_authorized=True, authorization_scope=self.profile.identity()["authorization_scope"],
            admitted_to_training=True, admitted_to_formal_comparison=False,
            final_competition_rules_adopted=False, learned_capability_certified=False,
            reward_contract=REWARD_CONTRACT,
            training_environment_parameters=copy.deepcopy(self.parameters))
        return result

    def identity(self):
        return self.contract_identity

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, actions):
        return self.env.step(actions)

    def close(self):
        return self.env.close()


def make_graph_env(scene, package=DEFAULT_PACKAGE, *, episode_s=60., common_preparation=True,
        interaction_profile=DEFAULT_PATH, kind="graph", graph_slot="a1", exact_check=False,
        contact_profile=ROOT/"config/contact_candidate_10ms.json",
        attack_patch=ROOT/"config/a1_lite_motion_patch_v2_candidate.json",
        action_subset=ROOT/"config/a1_lite_subset_v1.json",
        mechanical_stop_policy=ROOT/"config/mechanical_stop_candidate_v1.json"):
    """One shared opt-in factory for graph/graph, mixed both slots, and A2/A2."""
    if isinstance(episode_s, bool) or not isinstance(episode_s, numbers.Real) or episode_s != 60.:
        raise ValueError("Authorized shared interaction training requires a 60-second episode")
    if type(common_preparation) is not bool:
        raise ValueError("Explicit common_preparation Boolean required")
    profile = load_interaction_profile(interaction_profile)
    if isinstance(mechanical_stop_policy, MechanicalStopPolicy):
        mechanical_stop_policy.validate_source()
        mechanical_stop_policy = mechanical_stop_policy.source_path
    candidate = make_interaction_candidate_env(scene, package, kind=kind, graph_slot=graph_slot,
        exact_check=exact_check, common_preparation=False, contact_profile=contact_profile,
        attack_patch=attack_patch, action_subset=action_subset, mechanical_stop_policy=mechanical_stop_policy,
        **profile.candidate_options(kind))
    result = InteractionTrainingEnv(candidate, profile, kind=kind, graph_slot=graph_slot,
        exact_check=exact_check, common_preparation=common_preparation)
    return CommonPreparationEnv(result) if common_preparation else result
