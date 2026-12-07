"""Explicit bounded v7 learning adapter; not a formal-training admission.

The coordinator and workers use this importable factory, never substitute it
for the historical timed factory. Physics, scoring and public observations
remain the source-bound 30-second contact-review candidate.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import torch

from .a1_release import DEFAULT_PACKAGE
from .coordinated_idle_recovery_candidate import (
    make_coordinated_idle_recovery_env, OBSERVATION_VERSION,
)
from .timed_training import CONTACT_REVIEW_PATH, load_timed_profile


VERSION = "a1_idle_recovery_bounded_learning_adapter_v1"
FACTORY = "sim.a1_idle_recovery_training:make_graph_env"


class IdleRecoveryLearningEnv:
    def __init__(self, env, timed_profile=None):
        self.env = env
        self.profile = load_timed_profile(CONTACT_REVIEW_PATH) if timed_profile is None else timed_profile
        self._source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def identity(self):
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != self._source_sha:
            raise ValueError("Bounded idle-learning adapter changed after construction")
        result = copy.deepcopy(self.env.identity())
        # The action overlay intentionally renamed the old profile binding:
        # its score source remains current, its old recovery layer does not.
        # Expose that exact score identity to the timed coordinator without
        # changing or certifying the separately bound active recovery layer.
        self.profile.validate_source()
        result.update(factory=FACTORY, timed_scoring_profile=self.profile.identity(),
            bounded_learning_adapter=dict(
            version=VERSION, implementation_sha256=self._source_sha,
            scope="real PPO update/resume and diagnostics only; no formal admission",
            exact_resume="only identical new source/environment/encoder/curriculum",
            old_checkpoint_exact_resume=False, action_reward=False,
            forced_recovery=False, formal_training_admitted=False,
            timed_profile_scope="score source only; active recovery remains the explicit v7 candidate"))
        return result

    @property
    def contract_identity(self):
        return self.identity()


def make_graph_env(scene, package=DEFAULT_PACKAGE, *, episode_s=None,
                   common_preparation=True, timed_profile=CONTACT_REVIEW_PATH,
                   kind="graph", graph_slot="a1", exact_check=False,
                   shared_limit_profile=None, **unsupported):
    """Match worker kwargs while rejecting implicit physics/rule overrides."""
    profile = load_timed_profile(timed_profile)
    expected = load_timed_profile(CONTACT_REVIEW_PATH)
    if profile.identity() != expected.identity() or episode_s not in (None, 30.):
        raise ValueError("Idle learning requires its exact shared 30-second contact-review profile")
    if shared_limit_profile is not None or unsupported:
        raise ValueError("Idle learning cannot silently override its bound physics/control inputs")
    env = make_coordinated_idle_recovery_env(scene, package, kind=kind,
        graph_slot=graph_slot, common_preparation=common_preparation, exact_check=exact_check)
    try:
        identity = env.identity()
        score_source = identity.get("scoring_rule_source_profile", identity.get("timed_scoring_profile"))
        if (score_source != expected.identity()
                or (env.graph_slots and env.graph_observation_version != OBSERVATION_VERSION)):
            raise ValueError("Constructed idle-learning environment does not match its binding")
        return IdleRecoveryLearningEnv(env, expected)
    except BaseException:
        env.close()
        raise


def load_frozen_policy(path, env):
    """Read only an exact v7 boundary; never migrate old optimizer/history."""
    from .a1_complete_checkpoint import _read
    from .a1_complete_train import TIMED_VERSION, TIMED_CHECKPOINT_VERSION, _validate_timed_batch_history
    from .a1_encoder_factory import encoder_from_metadata, build_encoder
    from .a1_graph_policy import GraphPolicy
    from .a1_graph_train import _env_identity, _source_identity, weights_sha
    data, identity, provenance = _read(path)
    if (data.get("trainer_version") != TIMED_VERSION
            or data.get("checkpoint_version") != TIMED_CHECKPOINT_VERSION
            or identity.get("trainer") != TIMED_VERSION
            or identity.get("checkpoint") != TIMED_CHECKPOINT_VERSION
            or identity.get("env_factory") != FACTORY
            or identity.get("environment") != _env_identity(env)
            or identity.get("source_sha256") != _source_identity()):
        raise ValueError("Frozen idle policy requires the exact new source and environment")
    _validate_timed_batch_history(data)
    metadata = identity["policy"]
    encoder = encoder_from_metadata(metadata["encoder"])
    expected = build_encoder(env, {slot: env.observe(slot) for slot in env.graph_slots})
    if encoder.metadata() != expected.metadata():
        raise ValueError("Frozen idle encoder differs from current observations")
    with torch.random.fork_rng(devices=[]):
        policy = GraphPolicy(encoder, hidden_size=metadata["hidden_size"],
            decision_dt=metadata["decision_dt"],
            departure_hazard=metadata["initial_departure_hazard"]).cpu().eval()
    if policy.metadata() != metadata:
        raise ValueError("Frozen idle policy metadata changed")
    policy.load_state_dict(data["policy_state"], strict=True)
    if weights_sha(policy) != data["weights_sha256"] or any(
            not torch.isfinite(value).all() for value in policy.state_dict().values()):
        raise ValueError("Nonfinite or altered frozen idle policy")
    for value in policy.parameters():
        value.requires_grad_(False)
    provenance.update(weights_sha256=weights_sha(policy), optimizer_restored=False,
        exact_environment_checked=True, capability_certified=False)
    return policy, provenance
