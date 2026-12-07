"""Separate complete-course candidate for finite arm and handle depth stops.

The original continuous factory remains arm-only.  This explicit entry installs
exactly one source-bound contact guard on the same shared native environment;
it does not change physics, scoring, the thirty-second clock, or action curves.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .a1_continuous_candidate import (ContinuousCandidateEnv,
    _historical_topology_snapshot, make_action21_env)
from .a1_release import DEFAULT_PACKAGE
from .sword_arm_safety_cutoff import install_sword_contact_safety_cutoff
from .timed_training import CONTACT_REVIEW_PATH, load_timed_profile


VERSION = "complete_course_contact_cutoff_candidate_v2"
FACTORY = "sim.a1_contact_candidate:make_graph_env"
GUARD_VERSION = "sword_contact_depth_safety_cutoff_candidate_v2"


class ContactCandidateEnv(ContinuousCandidateEnv):
    def __init__(self, env, guard, *, historical_topology, topology_proof):
        self._contact_source_bytes = Path(__file__).read_bytes()
        super().__init__(env, guard, historical_topology=historical_topology,
                         topology_proof=topology_proof)

    def _check_guard(self):
        super()._check_guard()
        if Path(__file__).read_bytes() != self._contact_source_bytes:
            raise ValueError("Contact candidate adapter changed after construction")
        if self.guard.identity().get("version") != GUARD_VERSION:
            raise ValueError("Explicit arm-and-handle contact guard required")

    def identity(self):
        result = super().identity()
        result.update(factory=FACTORY,
            contact_continuous_candidate=dict(version=VERSION,
                implementation_sha256=hashlib.sha256(self._contact_source_bytes).hexdigest(),
                predecessor_factory="sim.a1_continuous_candidate:make_graph_env",
                predecessor_exact_resume=False,
                physical_control_score_actions_and_clock_unchanged=True,
                contact_cutoff_policy_version=GUARD_VERSION,
                installed_once_on_shared_physics=True,
                graph_mixed_and_continuous_A2_share_policy=True,
                old_factory_still_arm_only=True,
                automatic_retry=False, formal_comparison_admitted=False))
        return result


def make_graph_env(scene, package=DEFAULT_PACKAGE, *, episode_s=None,
                   common_preparation=True, timed_profile=CONTACT_REVIEW_PATH,
                   kind="graph", graph_slot="a1", exact_check=False,
                   shared_limit_profile=None, **unsupported):
    profile = load_timed_profile(timed_profile)
    if profile.identity() != load_timed_profile(CONTACT_REVIEW_PATH).identity():
        raise ValueError("Contact candidate requires the exact shared30s score profile")
    if episode_s not in (None, 30.) or shared_limit_profile is not None or unsupported:
        raise ValueError("Contact candidate cannot override horizon, control, physics or contact policy")
    # Start from the unguarded action21 environment, not the old guarded factory.
    env = make_action21_env(scene, package=package, episode_s=episode_s,
        common_preparation=common_preparation, timed_profile=timed_profile,
        kind=kind, graph_slot=graph_slot, exact_check=exact_check)
    try:
        historical, proof = _historical_topology_snapshot(scene, package, env, kind=kind,
            graph_slot=graph_slot, common_preparation=common_preparation, exact_check=exact_check)
        guard = install_sword_contact_safety_cutoff(env.physics)
        return ContactCandidateEnv(env, guard, historical_topology=historical, topology_proof=proof)
    except BaseException:
        env.close()
        raise
