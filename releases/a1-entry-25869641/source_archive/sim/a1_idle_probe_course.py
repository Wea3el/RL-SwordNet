"""At most four paired self-play episodes for bounded learning plumbing only.

This is not the complete A1 curriculum and does not inherit any historical
opportunity proof. It uses the actual v7 environment, unchanged common reset,
and a centrally selected frozen historical policy. No teacher or script acts.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import torch

from .a1_reward_contract import TIMED_CONTRACT_VERSION


VERSION = "a1_idle_paired_plumbing_course_v1"
SLOTS = ("a1", "a2")
EPISODE_TICKS = 30000
MAX_PREPARATION_TICKS = 60000
_ASSIGNMENT_KEYS = {"version", "pair_index", "learner_slot", "opponent_type"}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _ticks(seconds, name, *, positive=False):
    if (type(seconds) not in (int, float) or not math.isfinite(seconds)
            or seconds < 0. or positive and seconds <= 0.):
        raise ValueError("Finite physical duration required: " + name)
    ticks = round(seconds/.001)
    if abs(seconds-ticks*.001) > 1e-7:
        raise ValueError("Duration must lie on the actual 1ms grid: " + name)
    return ticks


def _sha_string(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _weights_sha(state):
    if not isinstance(state, dict) or not state or any(not isinstance(k, str) for k in state):
        raise ValueError("A real frozen historical policy state is required")
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError("Frozen historical policy tensors must be finite")
        digest.update(name.encode()); digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ProbeCurriculum:
    def __init__(self, max_episodes=4):
        if type(max_episodes) is not int or max_episodes not in (2, 4):
            raise ValueError("Plumbing probe permits exactly a two- or four-episode cap")
        self.source_path = Path(__file__).resolve()
        self._source_bytes = self.source_path.read_bytes()
        configuration = dict(max_episodes=max_episodes, episode_s=30., pair_size=2,
            batch_size=2, opponents="frozen_historical_selfplay_only", reset="common_default",
            teacher=False, forced_actions=False, reward_contract=TIMED_CONTRACT_VERSION,
            source_of_interaction_ticks="collector_actual_duration_on_1ms_grid",
            max_common_preparation_ticks=MAX_PREPARATION_TICKS)
        self._configuration_bytes = json.dumps(configuration, sort_keys=True).encode()
        self.source_sha256 = _digest(dict(source=hashlib.sha256(self._source_bytes).hexdigest(),
                                         configuration=configuration))

    @property
    def config(self):
        return json.loads(self._configuration_bytes)

    def validate_source(self):
        if self.source_path.read_bytes() != self._source_bytes:
            raise ValueError("Bounded plumbing course changed after construction")
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, curriculum_sha256=self.source_sha256,
            implementation_sha256=hashlib.sha256(self._source_bytes).hexdigest(),
            configuration=self.config, scope="bounded_PPO_update_resume_plumbing_only",
            historical_opportunity_identity_used=False, full_A1_course=False,
            curriculum_learning_effectiveness_certified=False,
            formal_training_admitted=False, reward_changed=False, policy_observation_changed=False)

    def validate_environment(self, env):
        from .a1_idle_recovery_training import FACTORY, VERSION as ADAPTER_VERSION
        from .coordinated_idle_recovery_candidate import OBSERVATION_VERSION, ACTION1
        from .a1_recovery import RECOVER_ACTION_NAME
        from .timed_training import CONTACT_REVIEW_PATH, load_timed_profile
        identity = env.identity()
        names = identity.get("action_names", [])
        if (identity.get("factory") != FACTORY
                or identity.get("bounded_learning_adapter", {}).get("version") != ADAPTER_VERSION
                or identity.get("timed_scoring_profile") != load_timed_profile(CONTACT_REVIEW_PATH).identity()
                or identity.get("graph_observation_version") != OBSERVATION_VERSION
                or identity.get("coordinated_graph_slots") != list(SLOTS)
                or identity.get("public_observation_size") != 89
                or identity.get("graph_feature_size") != 181
                or len(names) != 36 or names[1] != ACTION1 or names[35] != RECOVER_ACTION_NAME):
            raise ValueError("Probe requires the actual bounded v7 two-graph 30-second environment")
        return self

    def validate_timed_budget(self, completed_rounds, requested_rounds, episode_s,
                              min_choice_samples, max_wall_seconds):
        if (type(completed_rounds) is not int or completed_rounds < 0 or completed_rounds % 2
                or type(requested_rounds) is not int or requested_rounds != 2
                or completed_rounds+requested_rounds > self.config["max_episodes"]
                or type(episode_s) not in (int, float) or episode_s != 30.
                or type(min_choice_samples) is not int or not 1 <= min_choice_samples <= 100000
                or type(max_wall_seconds) not in (int, float) or not math.isfinite(max_wall_seconds)
                or not 0. < max_wall_seconds <= 1800.):
            raise ValueError("Probe permits paired two-episode updates within its four-episode lifetime cap")

    def validate_assignment(self, assignment):
        if (not isinstance(assignment, dict) or set(assignment) != _ASSIGNMENT_KEYS
                or assignment["version"] != VERSION or assignment["opponent_type"] != "selfplay"
                or assignment["learner_slot"] not in SLOTS
                or type(assignment["pair_index"]) is not int
                or not 0 <= assignment["pair_index"] < self.config["max_episodes"]//2):
            raise ValueError("Exact bounded selfplay probe assignment required")
        return assignment

    def describe_assignment(self, assignment, env, selfplay_opponent=None):
        self.validate_source(); self.validate_assignment(assignment); self.validate_environment(env)
        opponent = selfplay_opponent
        if (not isinstance(opponent, dict) or set(opponent) != {"kind", "state_dict", "identity_sha256"}
                or opponent["kind"] != "selfplay" or not _sha_string(opponent["identity_sha256"])
                or _weights_sha(opponent["state_dict"]) != opponent["identity_sha256"]):
            raise ValueError("Exact frozen historical selfplay opponent required")
        return dict(learner_slot=assignment["learner_slot"], opponent=copy.deepcopy(opponent),
            reset_kwargs={}, setup_spec=None,
            evidence_base=dict(probe_curriculum_assignment=copy.deepcopy(assignment),
                probe_scope="bounded_update_resume_plumbing_not_capability_training"),
            strict_reward_contract=True, reward_contract_version=TIMED_CONTRACT_VERSION)


def _totals():
    return dict(episodes=0, interaction_ticks=0, preparation_ticks=0, charged_ticks=0,
        slot_episodes={s:0 for s in SLOTS}, slot_interaction_ticks={s:0 for s in SLOTS})


class ProbeSchedule:
    def __init__(self, curriculum):
        if not isinstance(curriculum, ProbeCurriculum):
            raise ValueError("Explicit bounded plumbing curriculum required")
        self.curriculum = curriculum.validate_source()
        self.history, self.totals, self.pending = [], _totals(), None

    def reserve_pair(self, generator):
        self.curriculum.validate_source()
        if not isinstance(generator, torch.Generator):
            raise ValueError("Explicit coordinator generator required")
        if self.pending is not None or 2*len(self.history) >= self.curriculum.config["max_episodes"]:
            raise ValueError("Uncommitted pair or exhausted bounded plumbing course")
        # Fixed order is part of this minimal probe; no schedule optimization
        # or hidden random draw consumes the coordinator sampling stream.
        self.pending = [dict(version=VERSION, pair_index=len(self.history),
                             learner_slot=slot, opponent_type="selfplay") for slot in SLOTS]
        return copy.deepcopy(self.pending)

    def _validate_record(self, record, pair_index):
        keys = {"pair_index", "slots", "interaction_ticks", "preparation_ticks", "charged_ticks", "opponent_id"}
        if (not isinstance(record, dict) or set(record) != keys
                or type(record["pair_index"]) is not int or record["pair_index"] != pair_index
                or record["slots"] != list(SLOTS) or not _sha_string(record["opponent_id"])):
            raise ValueError("Malformed bounded probe pair record")
        for name, lo, hi in (("interaction_ticks", 1, EPISODE_TICKS),
                ("preparation_ticks", 0, MAX_PREPARATION_TICKS),
                ("charged_ticks", 1, EPISODE_TICKS+MAX_PREPARATION_TICKS)):
            values = record[name]
            if not isinstance(values, list) or len(values) != 2 or any(type(v) is not int or not lo <= v <= hi for v in values):
                raise ValueError("Malformed actual physical ticks: " + name)
        if any(c != d+p for c,d,p in zip(record["charged_ticks"], record["interaction_ticks"], record["preparation_ticks"])):
            raise ValueError("Probe charged ticks do not reconcile")

    def _apply(self, record):
        self.totals["episodes"] += 2
        for field in ("interaction_ticks", "preparation_ticks", "charged_ticks"):
            self.totals[field] += sum(record[field])
        for slot, ticks in zip(SLOTS, record["interaction_ticks"]):
            self.totals["slot_episodes"][slot] += 1
            self.totals["slot_interaction_ticks"][slot] += ticks

    def record_pair(self, assignments, evidences):
        self.curriculum.validate_source()
        if self.pending is None or assignments != self.pending or not isinstance(evidences, (list, tuple)) or len(evidences) != 2:
            raise ValueError("Both exact pending probe episodes must be recorded together")
        interaction, preparation, charged, opponents = [], [], [], []
        for offset, (assignment, evidence) in enumerate(zip(assignments, evidences)):
            self.curriculum.validate_assignment(assignment)
            if (not isinstance(evidence, dict) or evidence.get("status") != "complete"
                    or evidence.get("learner_slot") != assignment["learner_slot"]
                    or evidence.get("probe_curriculum_assignment") != assignment
                    or evidence.get("round_index") != 2*assignment["pair_index"]+offset
                    or evidence.get("opponent_type") != "selfplay"
                    or evidence.get("reward_contract") != TIMED_CONTRACT_VERSION
                    or not _sha_string(evidence.get("opponent_id"))
                    or not isinstance(evidence.get("termination"), dict)
                    or evidence["termination"].get("terminal") is not True
                    or evidence["termination"].get("invalid")
                    or evidence["termination"].get("status") in ("invalid", "numerical_fault", "evidence_fault")):
                raise ValueError("Probe evidence does not match its actual reserved episode")
            d = _ticks(evidence.get("duration_s"), "interaction", positive=True)
            setup = _ticks(evidence.get("setup_sim_seconds"), "setup")
            common = _ticks(evidence.get("common_preparation_sim_seconds"), "common preparation")
            match = _ticks(evidence.get("match_sim_seconds"), "match", positive=True)
            charge = _ticks(evidence.get("charged_physical_seconds"), "charged", positive=True)
            if (setup != 0 or match != d or charge != d+common
                    or type(evidence.get("steps")) is not int or evidence["steps"] != (d+19)//20):
                raise ValueError("Probe actual duration, steps and charged ticks do not reconcile")
            interaction.append(d); preparation.append(common); charged.append(charge)
            opponents.append(evidence["opponent_id"])
        if opponents[0] != opponents[1]:
            raise ValueError("Both probe slots must face the same centrally frozen opponent")
        record = dict(pair_index=len(self.history), slots=list(SLOTS), interaction_ticks=interaction,
                      preparation_ticks=preparation, charged_ticks=charged, opponent_id=opponents[0])
        self._validate_record(record, len(self.history))
        self._apply(record)
        self.history.append(record)
        self.pending = None

    def state_dict(self):
        self.curriculum.validate_source()
        if self.pending is not None:
            raise ValueError("Only a complete committed probe pair can be checkpointed")
        return dict(version=VERSION, curriculum_sha256=self.curriculum.source_sha256,
            completed_rounds=2*len(self.history), history=copy.deepcopy(self.history), totals=copy.deepcopy(self.totals))

    def load_state_dict(self, state, expected_rounds):
        self.curriculum.validate_source()
        if (not isinstance(state, dict)
                or set(state) != {"version", "curriculum_sha256", "completed_rounds", "history", "totals"}
                or state["version"] != VERSION or state["curriculum_sha256"] != self.curriculum.source_sha256
                or type(expected_rounds) is not int or expected_rounds < 0 or expected_rounds % 2
                or expected_rounds > self.curriculum.config["max_episodes"]
                or type(state["completed_rounds"]) is not int or state["completed_rounds"] != expected_rounds
                or not isinstance(state["history"], list) or len(state["history"])*2 != expected_rounds):
            raise ValueError("Exact bounded probe checkpoint identity and complete pairs required")
        fresh = ProbeSchedule(self.curriculum)
        for index, record in enumerate(state["history"]):
            fresh._validate_record(record, index)
            fresh._apply(record); fresh.history.append(copy.deepcopy(record))
        if _digest(fresh.totals) != _digest(state["totals"]):
            raise ValueError("Probe checkpoint aggregate accounting differs from pair history")
        self.history, self.totals, self.pending = fresh.history, fresh.totals, None
