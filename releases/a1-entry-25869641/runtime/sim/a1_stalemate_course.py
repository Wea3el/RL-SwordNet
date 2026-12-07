"""Small, explicit stalemate exposure course; never a full A1 curriculum.

The teacher prefix uses real existing actions from the common reset. Its
clock and score remain in the match, but the existing round_setup boundary
excludes all prefix decisions/rewards from PPO. Only the subsequent learner
is autonomous. The opponent is a fixed own-observation controller, not a
learned policy or an oracle. No physical state or diagnostic counter is reset.
"""
from __future__ import annotations

import copy
import hashlib
import math
from numbers import Real
from pathlib import Path
import time

import numpy as np
import torch

from . import a1_idle_probe_course as probe
from .a1_opponents import ReferenceDecision
from .a1_reward_contract import TIMED_CONTRACT_VERSION, validate_reward_step


VERSION = "a1_stalemate_teacher_prefix_course_v1"
SETUP_FACTORY = "sim.a1_stalemate_course:make_prefix_setup"
OPPONENT_FACTORY = "sim.a1_stalemate_course:make_opponent"
SLOTS = ("a1", "a2")
MODES = ("hold", "recover_reenter")
TRAIN_PREFIX_TICKS = (8020, 8220)
EVALUATION_PREFIX_TICKS = (8120, 8420)
FOUR_REQUESTS = ((260, "opponent", 25), (1120, "learner", 25),
                 (2520, "opponent", 1), (3220, "learner", 1))
PAIR_PATTERN = (("hold", 8020), ("recover_reenter", 8220),
                ("recover_reenter", 8020), ("hold", 8220))
ACTION_NAMES = {1: "cut_down_left_to_right", 25: "upright_side_ready_to_fresh_left_high_v2f",
                35: "recover_reverse_original_C2_v1"}
_ASSIGNMENT_KEYS = {"version", "pair_index", "learner_slot", "opponent_type", "opponent_mode", "prefix_ticks"}


def _source_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _clock_tick(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Finite own match clock required")
    return probe._ticks(float(value), "match clock")


def _observation_tick(observations):
    ticks = [_clock_tick(observations[s]["time_s"]) for s in SLOTS]
    if ticks[0] != ticks[1]:
        raise ValueError("Shared prefix clocks differ")
    return ticks[0]


def _mask(observation):
    mask = np.asarray(observation["mask"])
    if mask.shape != (36,) or mask.dtype.kind != "b" or not mask[0]:
        raise ValueError("Actual Boolean 36-action mask required")
    if not isinstance(observation["ready"], (bool, np.bool_)):
        raise ValueError("Actual Boolean ready flag required")
    return mask


class StalemateCurriculum:
    def __init__(self, max_episodes=8):
        if type(max_episodes) is not int or max_episodes not in (8, 12, 16):
            raise ValueError("Stalemate candidate permits an explicit 8, 12 or 16 episode cap")
        self.source_path = Path(__file__).resolve()
        self._source_bytes = self.source_path.read_bytes()
        self._probe_bytes = Path(probe.__file__).read_bytes()
        self._config = dict(max_episodes=max_episodes, episode_s=30., pair_size=2,
            allowed_batch_sizes=[2, 4, 6, 8], train_prefix_ticks=list(TRAIN_PREFIX_TICKS),
            evaluation_prefix_ticks=list(EVALUATION_PREFIX_TICKS),
            four_requests=[list(x) for x in FOUR_REQUESTS],
            pair_pattern=[list(x) for x in PAIR_PATTERN], modes=list(MODES),
            opponent="fixed_own_observation_controller_not_selfplay",
            teacher="real_actions_only_before_handoff_excluded_from_PPO",
            reset="unchanged_common_reset_only", reward_contract=TIMED_CONTRACT_VERSION)
        self.source_sha256 = probe._digest(dict(implementation=hashlib.sha256(self._source_bytes).hexdigest(),
            probe_dependency=hashlib.sha256(self._probe_bytes).hexdigest(), configuration=self._config))

    @property
    def config(self):
        return copy.deepcopy(self._config)

    def validate_source(self):
        if self.source_path.read_bytes() != self._source_bytes or Path(probe.__file__).read_bytes() != self._probe_bytes:
            raise ValueError("Stalemate course implementation changed after construction")
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, curriculum_sha256=self.source_sha256,
            implementation_sha256=hashlib.sha256(self._source_bytes).hexdigest(),
            probe_dependency_sha256=hashlib.sha256(self._probe_bytes).hexdigest(),
            configuration=self.config, full_A1_course=False, formal_training_admitted=False,
            scope="bounded_stalemate_exposure_candidate_not_learned_recovery_proof",
            teacher_prefix_enters_PPO=False, teacher_prefix_keeps_match_time_and_score=True,
            learner_actions_after_prefix="unrestricted_actual_policy_and_legal_mask",
            state_loading_or_time_reset=False, action_reward=False, historical_opportunity_identity_used=False)

    def validate_environment(self, env):
        probe.ProbeCurriculum.validate_environment(self, env)
        names = env.identity()["action_names"]
        if any(names[i] != name for i, name in ACTION_NAMES.items()):
            raise ValueError("Stalemate prefix requires the exact existing action1/25/35 semantics")
        return self

    def validate_timed_budget(self, completed_rounds, requested_rounds, episode_s,
                              min_choice_samples, max_wall_seconds):
        if (type(completed_rounds) is not int or completed_rounds < 0 or completed_rounds % 2
                or type(requested_rounds) is not int or requested_rounds not in self._config["allowed_batch_sizes"]
                or completed_rounds+requested_rounds > self._config["max_episodes"]
                or type(episode_s) not in (int, float) or episode_s != 30.
                or type(min_choice_samples) is not int or not 1 <= min_choice_samples <= 100000
                or type(max_wall_seconds) not in (int, float) or not math.isfinite(max_wall_seconds)
                or not 0. < max_wall_seconds <= 1800.):
            raise ValueError("Bounded paired stalemate exposure budget exceeded")

    def validate_assignment(self, assignment):
        if (not isinstance(assignment, dict) or set(assignment) != _ASSIGNMENT_KEYS
                or assignment["version"] != VERSION or assignment["opponent_type"] != "factory"
                or assignment["learner_slot"] not in SLOTS or type(assignment["pair_index"]) is not int
                or not 0 <= assignment["pair_index"] < self._config["max_episodes"]//2
                or (assignment["opponent_mode"], assignment["prefix_ticks"]) != PAIR_PATTERN[assignment["pair_index"] % 4]):
            raise ValueError("Exact stalemate training pair assignment required")
        return assignment

    def describe_assignment(self, assignment, env, selfplay_opponent=None):
        self.validate_assignment(assignment)
        if selfplay_opponent is not None:
            raise ValueError("Stalemate exposure is a declared fixed controller, not historical selfplay")
        result = build_worker_specs(assignment["learner_slot"], assignment["opponent_mode"], env,
            prefix_end_s=assignment["prefix_ticks"]*.001, curriculum=self)
        result["evidence_base"]["stalemate_assignment"] = copy.deepcopy(assignment)
        return result


def _load_spec(*, learner_slot, opponent_mode, prefix_end_s, expected_source_sha256,
               expected_curriculum_identity):
    if (learner_slot not in SLOTS or opponent_mode not in MODES
            or not isinstance(expected_curriculum_identity, dict)):
        raise ValueError("Explicit stalemate role, mode and identity required")
    config = expected_curriculum_identity.get("configuration", {})
    course = StalemateCurriculum(config.get("max_episodes"))
    ticks = _clock_tick(prefix_end_s)
    if (ticks not in TRAIN_PREFIX_TICKS+EVALUATION_PREFIX_TICKS
            or expected_source_sha256 != _source_sha()
            or expected_curriculum_identity != course.identity()):
        raise ValueError("Stalemate source/configuration/prefix differs from central assignment")
    return course, ticks


def _opponent_identity(course, mode, prefix_ticks):
    return dict(version=VERSION, course=course.identity(), opponent_type="stalemate_fixed_controller",
        mode=mode, not_before_match_tick=prefix_ticks,
        observes="own current clock, actual ready and actual legal mask only",
        recovery="at most one voluntary 35, then at most one actual-ready action1",
        state_reset=False, learner_or_future_information=False)


class StalemateOpponent:
    def __init__(self, course, mode, prefix_ticks):
        self.course, self.mode, self.prefix_ticks = course, mode, prefix_ticks
        self._identity = _opponent_identity(course, mode, prefix_ticks)
        self.phase, self.last_tick, self.requests = "before_recovery", None, []

    def identity(self):
        self.course.validate_source()
        return copy.deepcopy(self._identity)

    def diagnostics(self):
        return dict(opponent_type="stalemate_fixed_controller", mode=self.mode, phase=self.phase,
            requests=copy.deepcopy(self.requests), repeated_attack=False,
            post_prefix_controller_only=True, observes=self._identity["observes"])

    def act(self, observation, **kwargs):
        tick, mask = _clock_tick(observation["time_s"]), _mask(observation)
        if self.last_tick is not None and tick < self.last_tick:
            raise ValueError("Stalemate opponent clock rewound without a fresh controller")
        self.last_tick = tick
        if tick < self.prefix_ticks or self.mode == "hold":
            return ReferenceDecision(0)
        action = 0
        if self.phase == "before_recovery" and mask[35]:
            action, self.phase = 35, "recovering"
        elif self.phase == "recovering" and observation["ready"] and observation["action_idx"] == 0 and mask[1]:
            action, self.phase = 1, "reentered_once"
        if action:
            self.requests.append(dict(action_id=action, time_s=tick*.001))
        return ReferenceDecision(action)


def make_opponent(*, env, learner_slot, opponent_mode, prefix_end_s,
                  expected_source_sha256, expected_curriculum_identity):
    course, ticks = _load_spec(learner_slot=learner_slot, opponent_mode=opponent_mode,
        prefix_end_s=prefix_end_s, expected_source_sha256=expected_source_sha256,
        expected_curriculum_identity=expected_curriculum_identity)
    course.validate_environment(env)
    return StalemateOpponent(course, opponent_mode, ticks)


def make_prefix_setup(*, learner_slot, opponent_mode, prefix_end_s,
                      expected_source_sha256, expected_curriculum_identity):
    course, end_tick = _load_spec(learner_slot=learner_slot, opponent_mode=opponent_mode,
        prefix_end_s=prefix_end_s, expected_source_sha256=expected_source_sha256,
        expected_curriculum_identity=expected_curriculum_identity)

    def setup(*, env, obs, opponent, learner_slot: str, evidence, deadline,
              stop_request=None, persist_evidence=None, clock=time.monotonic):
        from .a1_graph_train import InvalidRound, TrainingInterrupted, _invalid_info, _plain, _UnresolvedContactAudit
        if learner_slot != selected_slot:
            raise ValueError("Teacher prefix physical slot differs from assignment")
        course.validate_source(); course.validate_environment(env)
        if opponent.identity() != _opponent_identity(course, opponent_mode, end_tick):
            raise ValueError("Teacher prefix and fixed opponent identities differ")
        other_slot = SLOTS[1-SLOTS.index(learner_slot)]
        record = dict(version=VERSION, status="running", prefix_ticks=end_tick,
            learner_slot=learner_slot, opponent_mode=opponent_mode, start_tick=_observation_tick(obs),
            excluded_from_PPO=True, resets_after_common_start=0, steps=0, requests=[],
            reward_by_slot={s:0. for s in SLOTS}, scoring_events=[],
            score_before=copy.deepcopy(env.physics.timed_match.score),
            diagnostic_counters_reset=False, native_state_written=False)
        evidence["stalemate_teacher_prefix"] = record
        audit = _UnresolvedContactAudit()
        record["unresolved_contact_audit"] = audit.summary
        last_info = None
        try:
            if record["start_tick"] != 0:
                raise InvalidRound("Teacher prefix must begin at the common match origin")
            for tick in range(0, end_tick, 20):
                if stop_request is not None:
                    stop_request.check()
                if clock() >= deadline:
                    raise TrainingInterrupted("wall_budget_during_stalemate_teacher_prefix")
                if _observation_tick(obs) != tick:
                    raise InvalidRound("Teacher prefix clock is not contiguous")
                actions = {s:0 for s in SLOTS}
                for scheduled_tick, role, action in FOUR_REQUESTS:
                    if scheduled_tick == tick:
                        slot = learner_slot if role == "learner" else other_slot
                        if not _mask(obs[slot])[action]:
                            raise InvalidRound("Actual mask rejects the fixed teacher-prefix request")
                        actions[slot] = action
                        record["requests"].append(dict(tick=tick, slot=slot, action_id=action))
                new, rewards, done, info = env.step(actions)
                record["steps"] += 1
                if _invalid_info(info):
                    record["last_info"] = _plain(info)
                    raise InvalidRound("Native invalidity during stalemate teacher prefix")
                validate_reward_step(rewards, done, info, contract_version=TIMED_CONTRACT_VERSION)
                audit.add(info.get("unresolved_contact_events"), info.get("tick"))
                for slot in SLOTS:
                    record["reward_by_slot"][slot] += float(rewards[slot])
                record["scoring_events"].extend(_plain(info.get("timed_events", [])))
                last_info = info
                record["score_after"] = _plain(info["score"])
                record["end_tick"] = _observation_tick(new)
                if done:
                    record["last_info"] = _plain(info)
                    raise InvalidRound("Teacher prefix terminated before autonomous handoff")
                if record["end_tick"] != tick+20:
                    raise InvalidRound("Teacher prefix must advance exactly one real control interval")
                obs = new
                if persist_evidence is not None and record["steps"] % 50 == 0:
                    persist_evidence(evidence)
            record.update(status="complete_teacher_prefix", consumed_sim_seconds=end_tick*.001,
                remaining_match_seconds=30.-end_tick*.001,
                recovery_diagnostics_at_handoff=_plain(last_info.get("recovery_diagnostics")),
                own_state_at_handoff={s:{k:_plain(obs[s].get(k)) for k in
                    ("node_idx", "action_idx", "ready", "reference_finished", "recovery_available", "recovering")} for s in SLOTS})
            reached = {s:bool(obs[s].get("reference_finished") and not obs[s]["ready"]
                and not obs[s].get("recovering") and obs[s].get("recovery_available") and _mask(obs[s])[35])
                for s in SLOTS}
            diagnostic_snapshot = last_info.get("recovery_diagnostics")
            diagnostic_slots = diagnostic_snapshot.get("slots", {}) if isinstance(diagnostic_snapshot, dict) else {}
            if not isinstance(diagnostic_slots, dict):
                diagnostic_slots = {}
            raw_feasibility = {}
            for slot in SLOTS:
                slot_diagnostics = diagnostic_slots.get(slot)
                current = slot_diagnostics.get("current") if isinstance(slot_diagnostics, dict) else None
                raw_feasibility[slot] = _plain(current.get("feasibility")) if isinstance(current, dict) else None
            record.update(target_state_reached=reached[learner_slot], target_state_reached_by_slot=reached,
                target_state_definition="reference_finished, not ready/recovering, and actual public recovery35 available",
                raw_feasibility_at_handoff=raw_feasibility,
                target_state_is_coverage_only_not_a_reset_or_acceptance_gate=True)
            if len(record["requests"]) != 4:
                raise InvalidRound("Teacher prefix did not execute exactly its four declared requests")
            course.validate_source()
            if persist_evidence is not None:
                persist_evidence(evidence)
            return obs
        except BaseException as exc:
            record.update(status="failed_teacher_prefix", error=f"{type(exc).__name__}: {exc}")
            if persist_evidence is not None:
                try:
                    persist_evidence(evidence)
                except Exception as diagnostic_error:
                    record["evidence_save_error"] = f"{type(diagnostic_error).__name__}: {diagnostic_error}"
            raise

    selected_slot = learner_slot
    return setup


def build_worker_specs(learner_slot, opponent_mode, env, *, prefix_end_s=8.02, curriculum=None):
    """Exact seven RoundJob fields; evaluation uses the same native prefix.

    The two held-out end times are permitted here, never by the training
    schedule. This only builds descriptors; it performs no reset or step.
    """
    course = StalemateCurriculum() if curriculum is None else curriculum
    if not isinstance(course, StalemateCurriculum):
        raise ValueError("Explicit StalemateCurriculum required")
    course.validate_source(); course.validate_environment(env)
    kwargs = dict(learner_slot=learner_slot, opponent_mode=opponent_mode,
        prefix_end_s=prefix_end_s, expected_source_sha256=_source_sha(),
        expected_curriculum_identity=course.identity())
    opponent = make_opponent(env=env, **kwargs)
    ticks = _clock_tick(prefix_end_s)
    return dict(learner_slot=learner_slot,
        opponent=dict(kind="factory", factory=OPPONENT_FACTORY, kwargs=copy.deepcopy(kwargs),
                      identity_sha256=probe._digest(opponent.identity())),
        setup_spec=dict(factory=SETUP_FACTORY, kwargs=copy.deepcopy(kwargs)), reset_kwargs={},
        evidence_base=dict(stalemate_course_identity=course.identity(),
            stalemate_exposure=dict(opponent_mode=opponent_mode, prefix_ticks=ticks,
                held_out_prefix=ticks in EVALUATION_PREFIX_TICKS,
                scope="teacher_prefix_then_autonomous_policy_not_full_A1_course")),
        strict_reward_contract=True, reward_contract_version=TIMED_CONTRACT_VERSION)


class StalemateSchedule:
    def __init__(self, curriculum):
        if not isinstance(curriculum, StalemateCurriculum):
            raise ValueError("Explicit bounded StalemateCurriculum required")
        self.curriculum = curriculum.validate_source()
        self.history, self.pending = [], None
        self.totals = dict(episodes=0, interaction_ticks=0, teacher_prefix_ticks=0,
            common_preparation_ticks=0, charged_ticks=0,
            slot_episodes={s:0 for s in SLOTS}, mode_episodes={m:0 for m in MODES})

    def reserve_pair(self, generator):
        self.curriculum.validate_source()
        if not isinstance(generator, torch.Generator) or self.pending is not None or 2*len(self.history) >= self.curriculum.config["max_episodes"]:
            raise ValueError("Generator, unreserved complete pair and remaining episode budget required")
        index = len(self.history)
        mode, ticks = PAIR_PATTERN[index % 4]
        self.pending = [dict(version=VERSION, pair_index=index, learner_slot=s,
            opponent_type="factory", opponent_mode=mode, prefix_ticks=ticks) for s in SLOTS]
        return copy.deepcopy(self.pending)

    def _validate_record(self, record, index):
        fields = {"pair_index", "slots", "opponent_mode", "prefix_ticks", "interaction_ticks",
                  "common_preparation_ticks", "charged_ticks", "opponent_id"}
        if (not isinstance(record, dict) or set(record) != fields or record["pair_index"] != index
                or type(record["pair_index"]) is not int or record["slots"] != list(SLOTS)
                or (record["opponent_mode"], record["prefix_ticks"]) != PAIR_PATTERN[index % 4]
                or not probe._sha_string(record["opponent_id"])):
            raise ValueError("Exact paired stalemate record required")
        for field, low, high in (("interaction_ticks", 1, 30000-record["prefix_ticks"]),
                ("common_preparation_ticks", 0, probe.MAX_PREPARATION_TICKS),
                ("charged_ticks", 1, 30000+probe.MAX_PREPARATION_TICKS)):
            values = record[field]
            if not isinstance(values, list) or len(values) != 2 or any(type(v) is not int or not low <= v <= high for v in values):
                raise ValueError("Malformed actual stalemate interval ticks")
        if any(c != d+p+record["prefix_ticks"] for c,d,p in zip(record["charged_ticks"], record["interaction_ticks"], record["common_preparation_ticks"])):
            raise ValueError("Stalemate prefix, policy interval and common preparation do not reconcile")

    def _apply(self, record):
        self.totals["episodes"] += 2
        self.totals["teacher_prefix_ticks"] += 2*record["prefix_ticks"]
        for field in ("interaction_ticks", "common_preparation_ticks", "charged_ticks"):
            self.totals[field] += sum(record[field])
        for slot in SLOTS:
            self.totals["slot_episodes"][slot] += 1
        self.totals["mode_episodes"][record["opponent_mode"]] += 2

    def record_pair(self, assignments, evidences):
        self.curriculum.validate_source()
        if self.pending is None or assignments != self.pending or not isinstance(evidences, (list, tuple)) or len(evidences) != 2:
            raise ValueError("Exact reserved stalemate pair and two evidences required")
        durations, preparations, charges, opponents = [], [], [], []
        for offset, (assignment, evidence) in enumerate(zip(assignments, evidences)):
            self.curriculum.validate_assignment(assignment)
            if not isinstance(evidence, dict):
                raise ValueError("Stalemate episode evidence must be an object")
            prefix = evidence.get("stalemate_teacher_prefix", {})
            terminal = evidence.get("termination", {})
            expected_requests = [dict(tick=t, slot=(assignment["learner_slot"] if role == "learner"
                else SLOTS[1-SLOTS.index(assignment["learner_slot"])]), action_id=action)
                for t, role, action in FOUR_REQUESTS]
            if (not isinstance(prefix, dict) or not isinstance(terminal, dict)
                    or evidence.get("status") != "complete" or evidence.get("learner_slot") != assignment["learner_slot"]
                    or evidence.get("stalemate_assignment") != assignment
                    or evidence.get("stalemate_course_identity") != self.curriculum.identity()
                    or evidence.get("round_index") != 2*assignment["pair_index"]+offset
                    or evidence.get("opponent_type") != "factory" or not probe._sha_string(evidence.get("opponent_id"))
                    or evidence.get("reward_contract") != TIMED_CONTRACT_VERSION
                    or terminal.get("terminal") is not True
                    or any(terminal.get(key) for key in ("invalid", "numerical_fault", "evidence_fault"))
                    or terminal.get("status") in ("invalid", "invalid_round", "numerical_fault", "evidence_fault")
                    or prefix.get("status") != "complete_teacher_prefix" or prefix.get("excluded_from_PPO") is not True
                    or prefix.get("start_tick") != 0 or prefix.get("end_tick") != assignment["prefix_ticks"]
                    or prefix.get("prefix_ticks") != assignment["prefix_ticks"]
                    or prefix.get("requests") != expected_requests
                    or prefix.get("steps") != assignment["prefix_ticks"]//20):
                raise ValueError("Stalemate evidence differs from its actual reserved prefix/pair")
            d = probe._ticks(evidence.get("duration_s"), "policy interval", positive=True)
            setup = probe._ticks(evidence.get("setup_sim_seconds"), "teacher prefix", positive=True)
            prep = probe._ticks(evidence.get("common_preparation_sim_seconds"), "common preparation")
            match = probe._ticks(evidence.get("match_sim_seconds"), "match", positive=True)
            charged = probe._ticks(evidence.get("charged_physical_seconds"), "charged", positive=True)
            if (setup != assignment["prefix_ticks"] or d+setup != match or match+prep != charged
                    or type(evidence.get("steps")) is not int or evidence["steps"] != (d+19)//20):
                raise ValueError("Actual teacher/policy/match ticks or collector steps disagree")
            durations.append(d); preparations.append(prep); charges.append(charged); opponents.append(evidence["opponent_id"])
        if opponents[0] != opponents[1]:
            raise ValueError("Both physical slots must face the same declared own-state controller")
        record = dict(pair_index=len(self.history), slots=list(SLOTS), opponent_mode=assignments[0]["opponent_mode"],
            prefix_ticks=assignments[0]["prefix_ticks"], interaction_ticks=durations,
            common_preparation_ticks=preparations, charged_ticks=charges, opponent_id=opponents[0])
        self._validate_record(record, len(self.history))
        self._apply(record); self.history.append(record); self.pending = None

    def state_dict(self):
        self.curriculum.validate_source()
        if self.pending is not None:
            raise ValueError("Cannot checkpoint an incomplete stalemate pair")
        return dict(version=VERSION, curriculum_sha256=self.curriculum.source_sha256,
            completed_rounds=2*len(self.history), history=copy.deepcopy(self.history), totals=copy.deepcopy(self.totals))

    def load_state_dict(self, state, expected_rounds):
        self.curriculum.validate_source()
        if (not isinstance(state, dict) or set(state) != {"version", "curriculum_sha256", "completed_rounds", "history", "totals"}
                or state["version"] != VERSION or state["curriculum_sha256"] != self.curriculum.source_sha256
                or type(expected_rounds) is not int or expected_rounds < 0 or expected_rounds % 2
                or expected_rounds > self.curriculum.config["max_episodes"]
                or type(state["completed_rounds"]) is not int or state["completed_rounds"] != expected_rounds
                or not isinstance(state["history"], list) or 2*len(state["history"]) != expected_rounds):
            raise ValueError("Exact bounded stalemate checkpoint required")
        fresh = StalemateSchedule(self.curriculum)
        for index, record in enumerate(state["history"]):
            fresh._validate_record(record, index); fresh._apply(record); fresh.history.append(copy.deepcopy(record))
        if probe._digest(fresh.totals) != probe._digest(state["totals"]):
            raise ValueError("Stalemate checkpoint aggregate differs from its actual pair records")
        self.history, self.totals, self.pending = fresh.history, fresh.totals, None
