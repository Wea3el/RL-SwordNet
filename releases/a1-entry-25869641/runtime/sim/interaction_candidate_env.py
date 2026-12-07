"""Explicit shared-interaction diagnostic; NOT a formal-training admission.

Only this factory installs the three experimental adjudication policies. Old
factories/defaults keep their previous rules. Physical model/control, finite
skill curves and 83 public observations are not repaired or replaced here.
The same-tick cost candidate is intentionally outside the old reward contract.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np

from .a1_common_preparation import CommonPreparationEnv, make_graph_env
from .a1_release import DEFAULT_PACKAGE
from .a2_contact_env import A2ContactDuel
from .a2_env import A2Config
from .mechanical_stop import load_mechanical_stop_policy


ROOT = Path(__file__).resolve().parents[1]
VERSION = "shared_interaction_diagnostic_candidate_v1"


class InteractionPolicies:
    """Independent per-environment state; identical configuration for both slots."""
    version = VERSION

    def __init__(self, mechanical_policy, *, validity_path, manifold_path, events_path,
                 validity_kind='legacy_v1'):
        from .weapon_contact_validity import load_weapon_contact_validity
        from .contact_manifold_policy import load_manifold_policy
        from .shared_tick_mechanical_candidate import load_shared_tick_candidate
        if validity_kind not in ('legacy_v1', 'sampled_v2'):
            raise ValueError("Explicit supported shared validity kind required")
        if validity_kind == 'sampled_v2':
            from .sampled_weapon_validity_candidate import load_sampled_weapon_validity
            self.validity = load_sampled_weapon_validity(validity_path)
        else:
            self.validity = load_weapon_contact_validity(validity_path)
        self.manifold = load_manifold_policy(manifold_path)
        self.events = load_shared_tick_candidate(events_path, mechanical_policy=mechanical_policy)
        self._identity = dict(version=VERSION, candidate_only=True, admitted_to_training=False,
            admitted_to_formal_comparison=False,
            validity=self.validity.identity(), manifold=self.manifold.identity(),
            same_tick_mechanical=self.events.identity(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            old_reward_contract_compatible=False,
            scope="diagnostic only; no action rewards, skipped invalid rounds or future recovery evidence")
        if validity_kind == 'sampled_v2':
            self._identity.update(version='shared_interaction_diagnostic_sampled_candidate_v2',
                validity_kind=validity_kind,
                scope="sampled shared-contact diagnostic; not a swept interval, hardware or learned-capability certificate")

    def identity(self):
        return copy.deepcopy(self._identity)

    def validate_source(self):
        for policy in (self.validity, self.manifold, self.events):
            policy.validate_source()
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != self._identity['implementation_sha256']:
            raise ValueError("Shared interaction implementation changed")


class InteractionCandidateEnv:
    """Thin opt-in adapter, installed before reset and common preparation.

    Diagnostics/provenance are info-only, not new policy observations. Continuous
    inputs are screened before the old loop can clip them or advance any state.
    """
    decision_dt = .02

    def __init__(self, env, policies, *, kind):
        self.env, self.kind = env, kind
        self.physics = getattr(env, 'physics', env)
        if getattr(self.physics, 'interaction_candidate', None) is not None:
            raise ValueError("Interaction candidates cannot be nested")
        cfg = self.physics.cfg
        if (cfg.episode_s != 60. or cfg.max_reference_speed_rad_s != 2.
                or cfg.tracking_leash_rad != .1 or any(cfg.joint_margin_rad)):
            raise ValueError("Candidate needs shared 60s/2rad/s/zero margins/0.1 observation units")
        self.policies = policies
        self.physics.interaction_candidate = policies

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, 'env'), name)

    @property
    def scene(self):
        return self.physics.scene

    @property
    def contract_identity(self):
        getter = getattr(self.env, 'identity', None)
        base = getter() if callable(getter) else self.env.contract_identity
        result = copy.deepcopy(base)
        result.update(interaction_candidate=self.policies.identity(),
            environment_purpose="explicit_shared_interaction_diagnostic",
            admitted_to_training=False, admitted_to_formal_comparison=False,
            reward="experimental shared physical settlement plus independent same-tick safety cost",
            reward_contract="NOT shared_physical_reward_contract_v1; adoption not authorized")
        return result

    def identity(self):
        return self.contract_identity

    def reset(self, **kwargs):
        self.policies.validate_source()
        if self.physics.interaction_candidate is not self.policies:
            raise ValueError("Shared interaction policy instance changed")
        return self.env.reset(**kwargs)

    def step(self, actions):
        if self.kind == 'a2':
            if not isinstance(actions, dict) or set(actions) != {'a1', 'a2'}:
                raise ValueError("Exactly two continuous physical-slot actions required")
            checked = {}
            for slot in ('a1', 'a2'):
                value = np.asarray(actions[slot])
                if value.shape != (7,) or value.dtype.kind not in 'fi' or not np.isfinite(value).all():
                    raise ValueError("Finite numeric seven-vector required before any state mutation")
                checked[slot] = value.astype(float, copy=True)
                if not np.isfinite(checked[slot]).all():
                    raise ValueError("Continuous action is not representable as a finite control vector")
            actions = checked
        return self.env.step(actions)

    def close(self):
        close = getattr(self.env, 'close', None)
        if callable(close):
            close()


def make_interaction_candidate_env(scene, package=DEFAULT_PACKAGE, *, kind='graph',
        graph_slot='a1', exact_check=False, common_preparation=True,
        contact_profile=ROOT/'config/contact_candidate_10ms.json',
        attack_patch=ROOT/'config/a1_lite_motion_patch_v2_candidate.json',
        action_subset=ROOT/'config/a1_lite_subset_v1.json',
        mechanical_stop_policy=ROOT/'config/mechanical_stop_candidate_v1.json',
        recovery_profile=None,
        validity_kind='legacy_v1',
        validity_path=ROOT/'config/weapon_contact_validity_candidate_v1.json',
        manifold_path=ROOT/'config/contact_manifold_candidate_v1.json',
        events_path=ROOT/'config/shared_tick_mechanical_candidate_v1.json'):
    """Construct graph/graph, mixed (either slot), or continuous/continuous.

    No old checkpoint is admitted and no optimizer is created. Common preparation
    consumes native time exactly as before; the competitive episode is still 60s.
    """
    if kind not in ('graph', 'mixed', 'a2') or type(exact_check) is not bool \
            or type(common_preparation) is not bool or graph_slot not in ('a1', 'a2'):
        raise ValueError("Explicit supported diagnostic kind/slot/Boolean switches required")
    if validity_kind not in ('legacy_v1', 'sampled_v2'):
        raise ValueError("Explicit supported shared validity kind required")
    if kind != 'mixed' and graph_slot != 'a1':
        raise ValueError("graph_slot applies only to mixed diagnostics")
    if kind == 'a2' and recovery_profile is not None:
        raise ValueError("Pure continuous A2 has no discrete A1 recovery profile")
    mechanical = load_mechanical_stop_policy(mechanical_stop_policy)
    policies = InteractionPolicies(mechanical, validity_path=validity_path,
                                   manifold_path=manifold_path, events_path=events_path,
                                   validity_kind=validity_kind)
    if kind == 'a2':
        base = A2ContactDuel(scene, cfg=A2Config(episode_s=60., joint_margin_rad=(0.,)*7,
            exact_check=exact_check), package=package, reference_mode='rate_limit_only',
            contact_profile=contact_profile, mechanical_stop_policy=mechanical)
    else:
        kwargs = dict(episode_s=60., exact_check=exact_check, contact_profile=contact_profile,
                      attack_patch=attack_patch, action_subset=action_subset,
                      mechanical_stop_policy=mechanical)
        if recovery_profile is not None:
            kwargs['recovery_profile'] = recovery_profile
        if kind == 'mixed':
            kwargs['graph_slot'] = graph_slot
        base = make_graph_env(scene, package, kind=kind, common_preparation=False, **kwargs)
    candidate = InteractionCandidateEnv(base, policies, kind=kind)
    return CommonPreparationEnv(candidate) if common_preparation else candidate
