"""Isolated voluntary action-1/11 reverse recovery candidate, never a default.

The old recovery loader and all formal factories are untouched. This explicit
diagnostic factory reuses the native low-level interaction implementation with
the exact existing contact, validity, manifold, mechanical and controller
parameters. Only the two-name recovery whitelist changes. Scoring uses the
unchanged v3 rule binding; its historical approved-base metadata is not the
active action-layer identity of this separate diagnostic.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .a1_recovery import RecoveryProfile, _CONTRACT as _OLD_CONTRACT
from .a1_release import DEFAULT_PACKAGE


ROOT = Path(__file__).resolve().parents[1]
VERSION = "a1_explicit_reverse_recovery_action1_candidate_v2"
DEFAULT_CANDIDATE_PATH = ROOT / "config/a1_action1_explicit_recovery_candidate_v2.json"
FACTORY = "sim.action1_recovery_candidate:make_action1_recovery_env"
_CONTRACT = dict(_OLD_CONTRACT, schema_version=2, name=VERSION,
    eligible_original_action_ids=[1, 11],
    eligible_original_action_names=["cut_down_left_to_right", "upright_side_ready_to_right_high_inward_v1"],
    scope="isolated_bounded_diagnostic_whitelist_1_11_not_training_admission",
    admitted_to_training=False, admitted_to_final_comparison=False)
_SOURCES = ("sim/action1_recovery_candidate.py", "sim/a1_recovery.py",
            "sim/feedback_policy.py", "sim/a1_graph_env.py")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _parse(raw):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate action1 recovery field: " + key)
            result[key] = value
        return result
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 16384:
        raise ValueError("Bounded source-bound action1 recovery JSON required")
    value = json.loads(raw, object_pairs_hook=unique,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite recovery field: " + x)))
    if (not isinstance(value, dict) or value != _CONTRACT or set(value) != set(_CONTRACT)
            or type(value.get("schema_version")) is not int
            or type(value.get("action_id")) is not int
            or any(type(i) is not int for i in value.get("eligible_original_action_ids", []))
            or type(value.get("maximum_reference_speed_rad_s")) not in (int, float)
            or value.get("admitted_to_training") is not False
            or value.get("admitted_to_final_comparison") is not False):
        raise ValueError("Only exact voluntary recovery whitelist [1, 11] is supported")
    return value


class Action1RecoveryProfile(RecoveryProfile):
    """Explicit subtype accepted by existing executors, rejected by old loader."""
    def __post_init__(self):
        cfg = _parse(self.source_bytes)
        object.__setattr__(self, "_eligible_names", tuple(cfg["eligible_original_action_names"]))
        if self.source_path is not None:
            object.__setattr__(self, "source_path", Path(self.source_path).resolve())
        object.__setattr__(self, "_implementation_sources", tuple(
            (name, _sha((ROOT/name).read_bytes())) for name in _SOURCES))

    def validate_source(self):
        if self.source_path is not None and self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Action1 recovery configuration changed after loading")
        _parse(self.source_bytes)
        for name, digest in self._implementation_sources:
            if _sha((ROOT/name).read_bytes()) != digest:
                raise ValueError("Action1 recovery implementation changed: " + name)
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, configuration=copy.deepcopy(_parse(self.source_bytes)),
            config_sha256=self.source_sha256, implementation_sha256=dict(self._implementation_sources),
            automatic_recovery=False, physical_state_reset=False, action_name_reward=False,
            admitted_to_training=False, admitted_to_final_comparison=False,
            learned_recovery_demonstrated=False,
            certificate_scope="same original C2 reverse continuity/speed only; native interaction unverified")


def load_action1_recovery_profile(path=DEFAULT_CANDIDATE_PATH):
    path = Path(path).resolve()
    return Action1RecoveryProfile(path.read_bytes(), path).validate_source()


class Action1RecoveryDiagnosticEnv:
    """Source-bound identity wrapper; no action rewrite or automatic recovery."""
    def __init__(self, env, recovery, *, kind, physical_binding):
        self.env, self.recovery, self.kind = env, recovery, kind
        self._physical_binding = copy.deepcopy(physical_binding)
        self._implementation_sha = _sha(Path(__file__).read_bytes())
        self._active = (dict(version=VERSION, applicable=False,
            reason="pure continuous A2 has no discrete recovery selector") if kind == "a2"
            else recovery.identity())
        self._step_active = dict(version=VERSION, applicable=kind != "a2",
            config_sha256=recovery.source_sha256, implementation_sha256=self._implementation_sha,
            eligible_original_action_ids=[1, 11] if kind != "a2" else [],
            automatic_recovery=False, physical_state_reset=False,
            admitted_to_training=False, candidate_only=True)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def _validate(self):
        self.recovery.validate_source()
        if _sha(Path(__file__).read_bytes()) != self._implementation_sha:
            raise ValueError("Action1 diagnostic factory changed after construction")

    @property
    def contract_identity(self):
        self._validate()
        result = copy.deepcopy(self.env.identity())
        # The score formula/contacts/physics source remains the existing v3
        # binding, but its old recovery whitelist is NOT our active action layer.
        source_rule = result.pop("timed_scoring_profile")
        result.update(factory=FACTORY, environment_purpose="isolated_action1_recovery_diagnostic",
            active_action1_recovery_candidate=copy.deepcopy(self._active),
            scoring_rule_source_profile=source_rule,
            scoring_rule_binding_scope="unchanged_v3_scoring_only_old_approved_recovery_base_is_historical_not_active",
            active_physical_policy_binding=copy.deepcopy(self._physical_binding),
            admitted_to_training=False, admitted_to_formal_comparison=False,
            research_training_authorized=False, formal_trainer_entrypoint=False,
            checkpoint_resume_compatible=False, learned_recovery_demonstrated=False,
            overlay_implementation_sha256=self._implementation_sha)
        return result

    def identity(self):
        return self.contract_identity

    def reset(self, **kwargs):
        self._validate()
        return self.env.reset(**kwargs)

    def step(self, actions):
        observations, rewards, done, info = self.env.step(actions)
        info = dict(info)
        info["active_action1_recovery_candidate"] = copy.deepcopy(self._step_active)
        info["scoring_rule_binding_scope"] = "unchanged_v3_scoring_only_not_active_recovery_identity"
        return observations, rewards, done, info

    def close(self):
        return self.env.close()


def make_action1_recovery_env(scene, package=DEFAULT_PACKAGE, *, kind="graph", graph_slot="a1",
                             common_preparation=True, exact_check=False):
    """Build the separate v3+common-control native candidate, without resetting.

    Graph/mixed sides retain exactly 36 selectors and voluntary action 35.
    Pure A2 has the identical seven continuous controls and no recovery privilege.
    No formal trainer, profile default, scoring definition, or checkpoint loader
    is changed. Construction alone is not a physical recovery certificate.
    """
    from .interaction_training import RECOVERY_TRAINING_PATH, load_interaction_profile
    from .interaction_candidate_env import make_interaction_candidate_env
    from .timed_training import (CONTACT_REVIEW_PATH, load_timed_profile,
                                  TimedTrainingEnv, TimedPreparationEnv)
    if kind not in ("graph", "mixed", "a2") or graph_slot not in ("a1", "a2") \
            or (kind != "mixed" and graph_slot != "a1") \
            or type(common_preparation) is not bool or type(exact_check) is not bool:
        raise ValueError("Explicit diagnostic kind, mixed graph slot and Boolean options required")
    recovery = load_action1_recovery_profile()
    # This fixed historical profile verifies ONLY the unchanged physical policy
    # files; do not deploy its _ResearchPolicies or claim its old action approval.
    physical = load_interaction_profile(RECOVERY_TRAINING_PATH)
    options = physical.candidate_options(kind)
    options.pop("recovery_profile", None)
    if kind != "a2":
        options["recovery_profile"] = recovery
    binding = dict(purpose="same_physical_definitions_only_not_old_recovery_admission",
        validity_kind=options["validity_kind"],
        files={key: dict(path=str(options[key]), sha256=_sha(Path(options[key]).read_bytes()))
               for key in ("validity_path", "manifold_path", "events_path")})
    base = make_interaction_candidate_env(scene, package, kind=kind, graph_slot=graph_slot,
        common_preparation=False, exact_check=exact_check, **options)
    try:
        timed = TimedTrainingEnv(base, load_timed_profile(CONTACT_REVIEW_PATH), kind=kind,
            graph_slot=graph_slot, exact_check=exact_check, common_preparation=common_preparation,
            shared_limit_profile=ROOT/"config/shared_limit_retreat_candidate_v1.json")
        env = TimedPreparationEnv(timed) if common_preparation else timed
        return Action1RecoveryDiagnosticEnv(env, recovery, kind=kind, physical_binding=binding)
    except BaseException:
        base.close()
        raise
