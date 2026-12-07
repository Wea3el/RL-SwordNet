"""Versioned 30/60-second cumulative-score candidates, never a profile override.

The public extension is identical for graph and continuous controllers. Graph
internal state remains private. A hit changes score, not pose, reference,
executor state, or the remaining match clock. Training/cluster admission is a
separate validation decision, not implied by constructing this environment.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import numbers
from pathlib import Path

import numpy as np

from .a1_common_preparation import CommonPreparationEnv
from .a1_graph_policy import TIMED_PUBLIC_VERSION
from .a1_release import DEFAULT_PACKAGE
from .interaction_training import (RECOVERY_TRAINING_PATH, load_interaction_profile,
                                   make_graph_env as make_interaction_env)


ROOT = Path(__file__).resolve().parents[1]
LEGACY_PATH = ROOT / "config/shared_timed_score_candidate_v1.json"
DEFAULT_PATH = ROOT / "config/shared_timed_score_30s_candidate_v2.json"
CONTACT_REVIEW_PATH = ROOT / "config/shared_timed_score_30s_contact_review_candidate_v3.json"
LEGACY_VERSION = "shared_timed_score_candidate_v1"
VERSION = "shared_timed_score_30s_candidate_v2"
CONTACT_REVIEW_VERSION = "shared_timed_score_30s_contact_review_candidate_v3"
FACTORY = "sim.timed_training:make_graph_env"
PUBLIC_SIZE = 89
REWARD_CONTRACT = "shared_timed_score_difference_reward_v1"
_IMPLEMENTATIONS = (
    "sim/timed_training.py", "sim/timed_scoring.py", "sim/a2_env.py",
    "sim/a1_graph_policy.py", "sim/a1_common_preparation.py",
    "sim/a1_graph_env.py", "sim/a1_a2_duel.py", "sim/interaction_training.py",
    "sim/settled_contact_ledger.py",
    "sim/shared_limit_retreat.py", "sim/shared_limit_adapter.py",
)
_CONTRACT = {
    "schema_version": 1, "name": VERSION,
    "scope": "local_candidate_implementation_and_validation_only",
    "admitted_to_training": False, "admitted_to_formal_comparison": False,
    "episode_s": 30., "scoring": "cumulative_points_without_pose_reset",
    "target_hit": "one_point_to_hitter_continue",
    "simultaneous_target_hit": "one_point_each_continue",
    "attributable_ordinary_foul": "one_point_to_opponent_continue_when_safe",
    "mechanical_safety": "reliable_causal_attribution_loss_else_unresolved_safety_abort",
    "numerical_or_evidence_fault": "invalid_hard_stop",
    "reward": "score_difference_increment_no_action_bonus_no_terminal_bonus",
    "public_observation_version": TIMED_PUBLIC_VERSION,
    "shared_observation_size": PUBLIC_SIZE,
    "rearm": {"clearance_m": .002, "continuous_dwell_s": .02, "foul_clear_dwell_s": .02,
              "scope": "all_active_opponent_target_regions_per_attacker", "hit_geometry": "unchanged"},
    "base_profile": {"path": "config/shared_interaction_recovery_training_v2.json",
                     "sha256": "3f75c5d368fb9d164ea8ba5968dad74e59b490d9a5980f5c723747afa290ac97"},
    "checkpoint_transition": "explicit_weights_only_migration_not_exact_resume",
    "physical_dynamics_action_library_and_continuous_action_size": "unchanged",
    "foul_event_deduplication": "settled_physical_component_pair_until_20ms_geometric_release_v2",
}
_LEGACY_CONTRACT = dict(_CONTRACT, name=LEGACY_VERSION, episode_s=60.)
_LEGACY_CONTRACT.pop("foul_event_deduplication")
_CONTACT_REVIEW_CONTRACT = dict(_CONTRACT, name=CONTACT_REVIEW_VERSION,
    unresolved_ordinary_contact="record_without_score_or_stop_only_when_physical_and_joint_checks_pass",
    candidate_risk="unattributed_contact_may_be_exploited_as_unpenalized_interference",
    admission="bounded_candidate_tests_only_not_formal_training")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate timed profile field: " + key)
        result[key] = value
    return result


def _parse(raw):
    cfg = json.loads(raw, object_pairs_hook=_unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite timed profile value: " + value)))
    if not isinstance(cfg, dict) or cfg not in (_CONTRACT, _LEGACY_CONTRACT, _CONTACT_REVIEW_CONTRACT):
        raise ValueError("Exact versioned timed candidate contract required")
    if (type(cfg["schema_version"]) is not int or type(cfg["shared_observation_size"]) is not int
            or any(type(cfg[k]) is not bool for k in ("admitted_to_training", "admitted_to_formal_comparison"))
            or type(cfg["episode_s"]) not in (int, float)
            or any(type(cfg["rearm"][k]) not in (int, float) for k in ("clearance_m", "continuous_dwell_s", "foul_clear_dwell_s"))):
        raise ValueError("Exact timed candidate value types required")
    return cfg


@dataclass(frozen=True)
class TimedTrainingProfile:
    source_path: Path
    source_bytes: bytes
    source_sha256: str
    implementation_sources: tuple
    base_profile: object

    @property
    def episode_s(self):
        return float(_parse(self.source_bytes)["episode_s"])

    @property
    def version(self):
        return _parse(self.source_bytes)["name"]

    def validate_source(self):
        _parse(self.source_bytes)
        if (self.source_path.read_bytes() != self.source_bytes or _sha(self.source_bytes) != self.source_sha256
                or type(self.implementation_sources) is not tuple
                or tuple(name for name, _ in self.implementation_sources) != _IMPLEMENTATIONS):
            raise ValueError("Timed candidate profile changed or identity malformed")
        for name, digest in self.implementation_sources:
            if _sha((ROOT / name).read_bytes()) != digest:
                raise ValueError("Timed candidate implementation changed: " + name)
        self.base_profile.validate_source()
        if (self.base_profile.source_path != RECOVERY_TRAINING_PATH
                or self.base_profile.source_sha256 != _CONTRACT["base_profile"]["sha256"]):
            raise ValueError("Timed candidate must use its exact source-bound recovery profile")
        return self

    def identity(self):
        cfg = _parse(self.source_bytes)
        result = dict(profile_version=cfg["name"], configuration=cfg,
            source_sha256=self.source_sha256, implementation_sources=dict(self.implementation_sources),
            base_profile=self.base_profile.identity(), factory=FACTORY,
            admitted_to_training=False, admitted_to_formal_comparison=False,
            learned_capability_certified=False, reward_contract=REWARD_CONTRACT,
            public_observation_version=TIMED_PUBLIC_VERSION, continuous_public_observation_size=PUBLIC_SIZE,
            graph_feature_count=181, graph_action_count=36, continuous_action_size=7,
            old_checkpoint_exact_resume_allowed=False)
        result["identity_sha256"] = _sha(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        return result


def load_timed_profile(path=DEFAULT_PATH):
    if isinstance(path, TimedTrainingProfile):
        return path.validate_source()
    source_path = Path(path)
    source_path = (ROOT / source_path if not source_path.is_absolute() else source_path).resolve()
    raw = source_path.read_bytes()
    _parse(raw)
    base = load_interaction_profile(RECOVERY_TRAINING_PATH)
    profile = TimedTrainingProfile(source_path, raw, _sha(raw),
        tuple((name, _sha((ROOT / name).read_bytes())) for name in _IMPLEMENTATIONS), base)
    return profile.validate_source()


class TimedTrainingEnv:
    decision_dt = .02
    public_size = PUBLIC_SIZE
    public_observation_version = TIMED_PUBLIC_VERSION

    def __init__(self, env, profile, *, kind, graph_slot, exact_check, common_preparation,
                 shared_limit_profile=None):
        from .timed_scoring import TimedScoringConfig
        self.env, self.profile, self.physics = env, profile, env.physics
        self.kind, self.graph_slot = kind, graph_slot
        # Historical opportunity proofs describe only the old, unmodified
        # entry trajectories. Keep their identity separate; it is not evidence
        # that any resulting timed match is successful or safe.
        self.legacy_opportunity_identity = (CommonPreparationEnv(env).identity()
            if common_preparation else copy.deepcopy(env.identity()))
        # The recovery profile's 60 s identity is historical topology evidence,
        # never the active timed horizon. Only this separately versioned layer
        # owns the approved clock change, before reset/preparation can occur.
        original_cfg = asdict(self.physics.cfg)
        if original_cfg["episode_s"] != 60. or self.physics.episode_ticks != 60000:
            raise ValueError("Timed horizon must start from the exact unstarted 60-second base")
        active_cfg = replace(self.physics.cfg, episode_s=profile.episode_s)
        if {k: v for k, v in asdict(active_cfg).items() if k != "episode_s"} != {
                k: v for k, v in original_cfg.items() if k != "episode_s"}:
            raise ValueError("Timed horizon change may not alter native control or physics")
        self.physics.cfg = active_cfg
        self.physics.episode_ticks = int(round(profile.episode_s / .001))
        self.parameters = dict(kind=kind, graph_slot=graph_slot if kind == "mixed" else None,
            episode_s=profile.episode_s, exact_check=exact_check, common_preparation=common_preparation)
        self.timed_config = TimedScoringConfig(version=profile.version, episode_s=profile.episode_s)
        expected = dict(version=profile.version, episode_s=profile.episode_s, rearm_clearance_m=.002,
                        rearm_dwell_s=.02, foul_rearm_dwell_s=.02)
        if asdict(self.timed_config) != expected:
            raise ValueError("Timed rule configuration differs from the source-bound candidate")
        self.physics.configure_timed_match(self.timed_config)
        self.shared_limit_control = None
        if shared_limit_profile is not None:
            if profile.version not in (VERSION, CONTACT_REVIEW_VERSION):
                raise ValueError("Shared control candidate requires the new 30-second profile")
            from .shared_limit_adapter import SharedLimitControl
            self.shared_limit_control = SharedLimitControl(self.physics, shared_limit_profile)
            self.parameters["shared_limit_profile"] = str(self.shared_limit_control.profile.source_path)
        # Metadata is immutable during a rollout. Rebuilding this large nested
        # profile every20ms reopens source files on the shared filesystem.
        # Reset and explicit compatibility checks still validate real bytes;
        # workers also revalidate both source and environment before accepting
        # an episode and the parent revalidates before every optimizer update.
        self._step_profile_identity = copy.deepcopy(self.profile.identity())

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def _map_observation(self, observation):
        value = observation.get("public") if isinstance(observation, dict) else observation
        value = np.asarray(value)
        if value.shape != (PUBLIC_SIZE,) or value.dtype.kind not in "fi" or not np.isfinite(value).all():
            raise ValueError("Timed candidate requires exactly 89 finite public fields")
        return dict(observation, public_observation_version=TIMED_PUBLIC_VERSION) if isinstance(observation, dict) else observation

    def _map_observations(self, observations):
        if observations is None:
            return None
        if not isinstance(observations, dict) or set(observations) != {"a1", "a2"}:
            raise ValueError("Both timed candidate physical slots required")
        return {slot: self._map_observation(observations[slot]) for slot in ("a1", "a2")}

    def observe(self, slot):
        return self._map_observation(self.env.observe(slot))

    @property
    def contract_identity(self):
        self.profile.validate_source()
        result = copy.deepcopy(self.env.identity())
        result.update(timed_scoring_profile=self.profile.identity(),
            environment_purpose="local_shared_timed_scoring_candidate",
            admitted_to_training=False, admitted_to_formal_comparison=False,
            research_training_authorized=False, learned_capability_certified=False,
            reward_contract=REWARD_CONTRACT, public_observation_size=PUBLIC_SIZE,
            public_observation_version=TIMED_PUBLIC_VERSION,
            continuous_observation="same 89 public physical, score, and rearm features in observer-relative order",
            timed_configuration=asdict(self.timed_config), training_environment_parameters=copy.deepcopy(self.parameters),
            episode_s=self.profile.episode_s,
            active_native_configuration=asdict(self.physics.cfg),
            legacy_interaction_horizon_scope="historical 60-second topology binding, not the active timed clock",
            old_checkpoint_exact_resume_allowed=False)
        if self.shared_limit_control is not None:
            result["shared_limit_control"] = self.shared_limit_control.identity()
        return result

    def identity(self):
        return self.contract_identity

    def reset(self, **kwargs):
        from .triangle_task import REGIONS
        self.profile.validate_source()
        self._step_profile_identity = copy.deepcopy(self.profile.identity())
        if self.shared_limit_control is not None:
            self.shared_limit_control.reset()
        self.env.reset(**kwargs)
        if self.shared_limit_control is not None:
            self.shared_limit_control.finish_reset()
        self.physics.timed_match.reset(tick=int(self.physics.tick),
            clearance=self.physics.scorer.clearance,
            active_regions=REGIONS if self.physics.goal is None else (self.physics.goal,))
        return self._map_observations({slot: self.env.observe(slot) for slot in ("a1", "a2")})

    def step(self, actions):
        observations, rewards, done, info = self.env.step(actions)
        result = dict(info)
        if "interaction_profile" in result:
            result["base_interaction_profile"] = result.pop("interaction_profile")
        result.update(timed_scoring_profile=copy.deepcopy(self._step_profile_identity), reward_contract=REWARD_CONTRACT,
            research_training_authorized=False)
        if self.shared_limit_control is not None:
            result["shared_limit_control"] = self.shared_limit_control.diagnostics()
        return self._map_observations(observations), rewards, done, result

    def close(self):
        return self.env.close()


class TimedPreparationEnv(CommonPreparationEnv):
    """Same native hold preparation, explicitly versioned extended observation."""

    @staticmethod
    def _public(observation):
        value = observation.get("public") if isinstance(observation, dict) else observation
        arr = np.asarray(value)
        if arr.shape != (PUBLIC_SIZE,) or arr.dtype.kind not in "fi" or not np.isfinite(arr).all():
            raise ValueError("Exactly 89 finite timed physical observation fields required")
        return arr

    @property
    def contract_identity(self):
        result = super().contract_identity
        result["common_preparation"].update(version="common_native_preparation_timed_v1",
            timed_candidate_source_sha256=_sha(Path(__file__).read_bytes()),
            public_observation_size=PUBLIC_SIZE, scoring_clock_origin="end_of_native_preparation")
        return result

    def reset(self, **kwargs):
        super().reset(**kwargs)
        self.physics.timed_match.start_competitive_clock(tick=int(self.physics.tick))
        return self._map_observations(self._read_observations())


def make_graph_env(scene, package=DEFAULT_PACKAGE, *, episode_s=None, common_preparation=True,
        timed_profile=DEFAULT_PATH, kind="graph", graph_slot="a1", exact_check=False,
        contact_profile=ROOT / "config/contact_candidate_10ms.json",
        attack_patch=ROOT / "config/a1_lite_motion_patch_v2_candidate.json",
        action_subset=ROOT / "config/a1_lite_subset_v1.json",
        mechanical_stop_policy=ROOT / "config/mechanical_stop_candidate_v1.json",
        shared_limit_profile=None):
    """Build new timed candidate only. No optimizer, cluster job, or admission."""
    profile = load_timed_profile(timed_profile)
    if episode_s is None:
        episode_s = profile.episode_s
    if isinstance(episode_s, bool) or not isinstance(episode_s, numbers.Real) or episode_s != profile.episode_s:
        raise ValueError("Timed episode horizon must match the selected versioned profile")
    if type(common_preparation) is not bool or type(exact_check) is not bool:
        raise ValueError("Explicit timed candidate Boolean switches required")
    # Preserve the base profile and its old opportunity identities verbatim;
    # TimedTrainingEnv owns the explicit active-horizon replacement above.
    base = make_interaction_env(scene, package=package, episode_s=60., common_preparation=False,
        interaction_profile=profile.base_profile, kind=kind, graph_slot=graph_slot,
        exact_check=exact_check, contact_profile=contact_profile, attack_patch=attack_patch,
        action_subset=action_subset, mechanical_stop_policy=mechanical_stop_policy)
    candidate = TimedTrainingEnv(base, profile, kind=kind, graph_slot=graph_slot,
        exact_check=exact_check, common_preparation=common_preparation,
        shared_limit_profile=shared_limit_profile)
    return TimedPreparationEnv(candidate) if common_preparation else candidate
