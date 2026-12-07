"""Explicit fault-isolation candidate on the unchanged shared native game.

This is not a permissive physics wrapper: the native game still stops at its
original fault tick. The installed policy distinguishes a trusted prefix from
an unusable round and hard system faults. No old factory is changed.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from .a1_continuous_candidate import (ContinuousCandidateEnv,
    _historical_topology_snapshot, make_action21_env)
from .a1_release import DEFAULT_PACKAGE
from .round_isolation import install_round_isolation, finalize_isolation_result
from .timed_training import CONTACT_REVIEW_PATH, load_timed_profile


VERSION = "complete_course_fault_isolation_candidate_v3"
FACTORY = "sim.a1_isolation_candidate:make_graph_env"
EXPECTED_LIMITS = dict(max_consecutive_empty_batches=3, max_consecutive_rebuilds=3)


class IsolationCandidateEnv(ContinuousCandidateEnv):
    def __init__(self, env, guard, *, historical_topology, topology_proof):
        self._isolation_source_bytes = Path(__file__).read_bytes()
        self.round_isolation_policy = guard
        self._isolation_limits = copy.deepcopy(guard.limits())
        if (self._isolation_limits != EXPECTED_LIMITS or
                any(type(value) is not int for value in self._isolation_limits.values())):
            raise ValueError("The frozen three-empty-batch/three-rebuild limits are required")
        super().__init__(env, guard, historical_topology=historical_topology,
                         topology_proof=topology_proof)

    @property
    def isolation_limits(self):
        """Operational experiment limits, never contact or control thresholds."""
        return copy.deepcopy(self._isolation_limits)

    def _check_guard(self):
        super()._check_guard()
        if (Path(__file__).read_bytes() != self._isolation_source_bytes or
                getattr(self.env.physics, "round_isolation_policy", None) is not self.guard or
                self.round_isolation_policy is not self.guard or
                self.guard.limits() != self._isolation_limits):
            raise ValueError("Explicit source-bound shared round-isolation policy required")

    def identity(self):
        result = super().identity()
        policy = self.guard.identity()
        result.update(factory=FACTORY, round_isolation_policy=copy.deepcopy(policy),
            fault_isolation_candidate=dict(version=VERSION,
                implementation_sha256=hashlib.sha256(self._isolation_source_bytes).hexdigest(),
                policy_identity=copy.deepcopy(policy), operational_limits=self.isolation_limits,
                predecessor_factory="sim.a1_contact_candidate:make_graph_env",
                predecessor_exact_resume=False,
                physical_control_score_actions_and_clock_unchanged=True,
                installed_once_on_shared_physics=True,
                graph_mixed_and_continuous_A2_share_policy=True,
                continuous_A2_trainer_admitted=False,
                continuous_A2_scope="shared environment interface only; legacy83-feature A2 trainer not migrated",
                prior_continuous_metadata_scope="unchanged topology/control binding, not old active cutoff policy",
                score_at_abort_is_diagnostic_not_match_outcome=True,
                no_abort_win_draw_or_action_bonus=True,
                automatic_retry=False, formal_comparison_admitted=False))
        return result

    def step(self, actions):
        # The lower invalid result keeps obs=None until all ordinary wrappers
        # have passed it through. Only this outermost layer labels a verified
        # discard; it never tries to encode a nonfinite physical observation.
        return finalize_isolation_result(self.env.step(actions), self.guard)


def make_graph_env(scene, package=DEFAULT_PACKAGE, *, episode_s=None,
                   common_preparation=True, timed_profile=CONTACT_REVIEW_PATH,
                   kind="graph", graph_slot="a1", exact_check=False,
                   shared_limit_profile=None, **unsupported):
    profile = load_timed_profile(timed_profile)
    if profile.identity() != load_timed_profile(CONTACT_REVIEW_PATH).identity():
        raise ValueError("Isolation candidate requires the exact shared30s score profile")
    if episode_s not in (None, 30.) or shared_limit_profile is not None or unsupported:
        raise ValueError("Isolation candidate cannot override horizon, control, physics or isolation policy")
    env = make_action21_env(scene, package=package, episode_s=episode_s,
        common_preparation=common_preparation, timed_profile=timed_profile,
        kind=kind, graph_slot=graph_slot, exact_check=exact_check)
    try:
        historical, proof = _historical_topology_snapshot(scene, package, env, kind=kind,
            graph_slot=graph_slot, common_preparation=common_preparation, exact_check=exact_check)
        guard = install_round_isolation(env.physics)
        return IsolationCandidateEnv(env, guard, historical_topology=historical, topology_proof=proof)
    except BaseException:
        env.close()
        raise
