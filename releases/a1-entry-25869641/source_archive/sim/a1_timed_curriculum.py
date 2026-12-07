"""Explicit migration of course sampling, not inheritance of timed-match proof.

Historical proofs retain their original first-hit scope. Only their integrity
and the current unchanged reference topology are used here. A new scoring rule
requires its own native continuous-match checks before deployment admission.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path

from .a1_complete_curriculum import (CompleteCurriculumSchedule, DEFAULT_PATH,
    load_complete_curriculum)
from .a1_complete_opportunity_jobs import (make_worker_opponent as _legacy_opponent,
                                         build_worker_specs)
from .a1_graph_train import _digest
from .a1_opponents import PassiveOpponent, bind_reference
from .a1_reward_contract import TIMED_CONTRACT_VERSION

VERSION = "a1_timed_score_course_candidate_v1"


class _TopologyView:
    def __init__(self, env):
        self.env = env
        self._identity = copy.deepcopy(env.legacy_opportunity_identity)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def identity(self):
        return copy.deepcopy(self._identity)


def make_timed_opponent(*, env, **kwargs):
    # This view only binds a scripted opponent's existing graph paths. Actual
    # actions still run in the new timed environment, never in this view.
    return _legacy_opponent(env=_TopologyView(env), **kwargs)


class TimedCurriculum:
    def __init__(self, base, timed_profile):
        self.base, self.timed_profile = base, timed_profile
        self._implementation_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def __getattr__(self, name):
        return getattr(self.base, name)

    @property
    def source_sha256(self):
        return _digest(dict(base=self.base.source_sha256,
            implementation=self._implementation_sha,
            timed=self.timed_profile.source_sha256))

    def validate_source(self):
        self.base.validate_source()
        self.timed_profile.validate_source()
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != self._implementation_sha:
            raise ValueError("Timed curriculum changed after binding")
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, base_courses=self.base.identity(),
            timed_profile=self.timed_profile.identity(), implementation_sha256=self._implementation_sha,
            curriculum_sha256=self.source_sha256, category_weights_unchanged=True,
            historical_evidence_scope="original first-hit trajectory evidence only; not timed-match admission",
            new_timed_native_admission=False, labels_in_observation=False,
            action_rewards=False, forced_attack_defence_switching=False)

    def require_complete_evidence(self, env=None):
        # Do not falsely relabel old first-hit proof as evidence for new rules.
        result = self.base.require_complete_evidence()
        if env is not None:
            self.validate_environment(env)
        return result

    def validate_environment(self, env):
        identity = env.identity()
        if identity.get("timed_scoring_profile") != self.timed_profile.identity():
            raise ValueError("Timed course needs the exact new shared environment")
        self.base.catalog.bind_environment(_TopologyView(env))
        self.require_complete_evidence()
        return self

    def validate_timed_budget(self, completed_rounds, requested_rounds, episode_s,
                              min_choice_samples, max_wall_seconds):
        if any(type(n) is not int or n < 0 or n % 2 for n in (completed_rounds, requested_rounds)) \
                or not 2 <= requested_rounds <= 8 or episode_s != self.timed_profile.episode_s \
                or type(min_choice_samples) is not int or min_choice_samples < 1 \
                or not isinstance(max_wall_seconds, (int, float)) or isinstance(max_wall_seconds, bool) \
                or not math.isfinite(max_wall_seconds) or not 0 < max_wall_seconds <= 86400 \
                or completed_rounds + requested_rounds > self.base.config["max_stage_rounds"]:
            raise ValueError("Timed candidate requires bounded full-match paired sampling")

    def describe_assignment(self, assignment, env, selfplay_opponent=None):
        self.validate_environment(env)
        self.base.validate_assignment(assignment)
        kind, slot = assignment["opponent_type"], assignment["learner_slot"]
        if kind == "credible_threat":
            result = build_worker_specs(self.base.catalog, assignment["opportunity_id"],
                                        slot, _TopologyView(env))
        else:
            if kind == "selfplay":
                if not isinstance(selfplay_opponent, dict) or set(selfplay_opponent) != {
                        "kind", "state_dict", "identity_sha256"} or selfplay_opponent["kind"] != "selfplay":
                    raise ValueError("Explicit frozen historical self-play opponent required")
                opponent = copy.deepcopy(selfplay_opponent)
            else:
                opponent = dict(kind="passive", identity_sha256=_digest(PassiveOpponent().identity()))
            result = dict(learner_slot=slot, opponent=opponent, setup_spec=None,
                reset_kwargs={"goal": assignment["region"]} if kind == "passive" else {},
                evidence_base={}, strict_reward_contract=True,
                reward_contract_version=TIMED_CONTRACT_VERSION)
        if result["setup_spec"] is not None:
            raise ValueError("Timed candidate forbids teacher-prefix courses until separately validated")
        if result["opponent"]["kind"] == "factory":
            result["opponent"]["factory"] = "sim.a1_timed_curriculum:make_timed_opponent"
        result["reward_contract_version"] = TIMED_CONTRACT_VERSION
        result["evidence_base"]["complete_curriculum_assignment"] = copy.deepcopy(assignment)
        result["evidence_base"]["timed_course_version"] = VERSION
        if kind == "credible_threat":
            descriptor = self.base.catalog.get_descriptor(assignment["opportunity_id"], slot)
            reference = self.base.catalog.reference_curriculum.references
            bound = {region: bind_reference(spec, env.node_names, env.action_names, env.catalog)
                     for region, spec in reference.items()}
            chain = self.base.catalog._bound_reference(descriptor, bound, env)["chain"]
            delay = descriptor["start_delay_s"]
            end = chain[-1]["not_before_s"] + chain[-1]["duration_s"] + delay
            attacks_end = [edge["not_before_s"] + edge["duration_s"] + delay for edge in chain
                           if env.catalog["actions"][env.action_names[edge["action_id"]]]["kind"] == "attack"]
            result["evidence_base"]["timed_horizon_coverage"] = dict(
                competitive_horizon_s=self.timed_profile.episode_s,
                nominal_full_reference_end_s=end, nominal_attack_ends_s=attacks_end,
                nominal_full_recovery_fits=end <= self.timed_profile.episode_s,
                nominal_all_attacks_fit=all(t <= self.timed_profile.episode_s for t in attacks_end),
                interpretation="nominal topology only; actual readiness may delay execution; time limit may cut recovery",
                full_chain_capability_certified=False)
        return result


def load_timed_curriculum(path=DEFAULT_PATH, *, timed_profile, evidence_registry=None):
    return TimedCurriculum(load_complete_curriculum(path,
        evidence_registry=evidence_registry), timed_profile).validate_source()
