"""Candidate full-A1 opportunities scheduled by actual interaction time.

The scheduler does not choose learner actions, supply future labels, reshape
rewards, shorten losing rounds or count preparation as learning exposure.
Every reservation is a complete physical-slot pair. Only a successfully
recorded pair changes the ledger; a trainer discarding an incomplete PPO batch
must restore its saved scheduler AND central RNG boundary. Native evidence is
an explicit external binding, not inferred from action names or topology.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

import torch

from .a1_complete_opportunities import load_opportunities
from .a1_complete_opportunity_jobs import build_worker_specs
from .a1_opponents import PassiveOpponent
from .a1_reward_contract import INTERACTION_CONTRACT_VERSION


VERSION = "a1_complete_interaction_time_curriculum_v1_candidate"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "config/a1_complete_curriculum_v1_candidate.json"
SLOTS = ("a1", "a2")
REGIONS = ("left", "right", "upper")
ENABLED = ("common_left_single_d020", "common_right_single_d040",
           "common_upper_single_d000", "common_upper_single_d020",
           "common_left_right_continuous_d000")
MAX_FILE_BYTES = 8 * 1024 * 1024
ASSIGNMENT_FIELDS = {"version", "pair_index", "opponent_type", "learner_slot", "region", "opportunity_id"}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(raw):
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_FILE_BYTES:
        raise ValueError("Bounded JSON bytes required")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate curriculum/evidence key: " + key)
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def _ticks(value, name, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value <= 0):
        raise ValueError("Finite nonnegative physical seconds required: " + name)
    ticks = round(value / .001)
    if abs(value - ticks * .001) > 1e-7:
        raise ValueError("Physical duration must match the 1ms native grid: " + name)
    return ticks


def _parse_config(raw):
    cfg = _json(raw)
    expected = dict(
        schema_version=1, name="A1 complete interaction-time curriculum candidate v1",
        status="candidate_not_deployment_admission", admitted_to_training=False,
        episode_s=60, decision_dt_s=.02, accounting_tick_s=.001, episodes_per_update=8,
        category_share_percent={"selfplay": 50, "credible_threat": 35, "passive": 15},
        threat_continuous_percent=25, primary_region_balance=list(REGIONS),
        direction_accounting="entire interaction credited to first declared incoming region; later continuous cycles are not fake independent exposure",
        minimum_common_start_threat_percent=50, enabled_opportunity_ids=list(ENABLED),
        excluded_pending_opportunity_ids=["common_right_left_continuous_d000"],
        evidence_registry_filename="a1_complete_evidence_registry_v1.json",
        max_stage_rounds=20000, max_stage_wall_seconds=86400,
        target_charged_physics_seconds=21600)
    if not isinstance(cfg, dict) or _digest(cfg) != _digest(expected):
        raise ValueError("Exact complete-curriculum candidate configuration required")
    return cfg


@dataclass(frozen=True)
class CompleteCurriculum:
    source_path: Path
    source_bytes: bytes
    registry_path: Path
    registry_bytes: bytes
    proof_files: tuple
    catalog: object
    implementation_sha256: str = field(default_factory=lambda: _sha(Path(__file__).read_bytes()))

    @property
    def source_sha256(self):
        return _sha(self.source_bytes)

    def validate_source(self):
        if self.source_path.read_bytes() != self.source_bytes or \
                self.registry_path.read_bytes() != self.registry_bytes or \
                _sha(Path(__file__).read_bytes()) != self.implementation_sha256:
            raise ValueError("Complete curriculum/registry/implementation changed after loading")
        _parse_config(self.source_bytes)
        self.catalog.validate_source()
        for path, raw in self.proof_files:
            if path.read_bytes() != raw:
                raise ValueError("Native opportunity proof changed after loading")
        return self

    @property
    def config(self):
        self.validate_source()
        return _parse_config(self.source_bytes)

    def _proofs(self):
        records = _json(self.registry_bytes)
        if not isinstance(records, dict) or set(records) != {"schema_version", "opportunities"} or \
                type(records["schema_version"]) is not int or records["schema_version"] != 1 or \
                not isinstance(records["opportunities"], list) or len(records["opportunities"]) > 100:
            raise ValueError("Exact native opportunity registry schema required")
        files = {str(path): _json(raw) for path, raw in self.proof_files}
        result = {}
        for row in records["opportunities"]:
            fields = {"opportunity_id", "learner_slot", "status", "window_s", "evidence_sha256", "evidence_file"}
            if not isinstance(row, dict) or set(row) != fields or row["status"] != "passed_native_opportunity":
                raise ValueError("Exact passed-native registry row required")
            descriptor = self.catalog.get_descriptor(row["opportunity_id"], row["learner_slot"])
            key = (row["opportunity_id"], row["learner_slot"])
            if key in result:
                raise ValueError("Duplicate native opportunity slot evidence")
            _ticks(row["window_s"], "native evidence window", positive=True)
            if row["window_s"] < (60 if descriptor["continuous"] else 25):
                raise ValueError("Native evidence does not cover the declared opportunity window")
            path = (self.registry_path.parent / row["evidence_file"]).resolve()
            pack = files.get(str(path))
            if not isinstance(pack, dict) or pack.get("version") != "a1_complete_native_opportunity_proofs_v1" or \
                    not isinstance(pack.get("expected_environment_identity"), dict) or not isinstance(pack.get("proofs"), list):
                raise ValueError("Bound native opportunity proof pack required")
            raw = next(raw for p, raw in self.proof_files if p == path)
            if _sha(raw) != row["evidence_sha256"]:
                raise ValueError("Native opportunity evidence SHA256 mismatch")
            matched = [p for p in pack["proofs"] if isinstance(p, dict) and
                       p.get("opportunity_id") == key[0] and p.get("learner_slot") == key[1]]
            if len(matched) != 1 or matched[0].get("verified") is not True or \
                    type(matched[0].get("window_s")) not in (int, float) or \
                    matched[0]["window_s"] != row["window_s"]:
                raise ValueError("Exact opportunity/slot verified proof missing or ambiguous")
            result[key] = dict(row=row, environment=pack["expected_environment_identity"])
        return result

    def require_complete_evidence(self, env=None):
        self.validate_source()
        proofs = self._proofs()
        required = {(name, slot) for name in ENABLED for slot in SLOTS}
        missing = required - proofs.keys()
        if missing:
            raise ValueError("Complete curriculum blocked; no silent direction/cycle redistribution: " + repr(sorted(missing)))
        if env is not None:
            identity = env.identity()
            if any(proofs[key]["environment"] != identity for key in required):
                raise ValueError("Native opportunity evidence binds another environment identity")
        return proofs

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, curriculum_sha256=self.source_sha256,
            registry_sha256=_sha(self.registry_bytes), implementation_sha256=self.implementation_sha256,
            proof_sha256={str(p): _sha(raw) for p, raw in self.proof_files},
            catalog_identity=self.catalog.identity(), configuration=self.config,
            admitted_to_training=False, scope="curriculum implementation and native opportunity evidence; not deployment receipt",
            direction_accounting=self.config["direction_accounting"],
            reward_changed=False, learner_labels_added=False, learner_mask_changed=False)

    def validate_environment(self, env):
        self.catalog.bind_environment(env)
        self.require_complete_evidence(env)
        return self

    def validate_budget(self, completed_rounds, requested_rounds, episode_s, episodes_per_update, max_wall_seconds):
        for value in (completed_rounds, requested_rounds):
            if type(value) is not int or value < 0 or value % 8:
                raise ValueError("Only complete eight-round PPO boundaries are supported")
        if requested_rounds <= 0 or episodes_per_update != 8 or type(episodes_per_update) is not int or \
                type(episode_s) not in (int, float) or episode_s != 60 or \
                type(max_wall_seconds) not in (int, float) or not math.isfinite(max_wall_seconds) or \
                not 0 < max_wall_seconds <= self.config["max_stage_wall_seconds"] or \
                completed_rounds + requested_rounds > self.config["max_stage_rounds"]:
            raise ValueError("Complete-curriculum budget or common 60-second round mismatch")

    def validate_assignment(self, row):
        if not isinstance(row, dict) or set(row) != ASSIGNMENT_FIELDS or row["version"] != VERSION or \
                type(row["pair_index"]) is not int or row["pair_index"] < 0 or row["learner_slot"] not in SLOTS:
            raise ValueError("Exact complete-curriculum assignment required")
        kind, region, name = row["opponent_type"], row["region"], row["opportunity_id"]
        if kind == "selfplay":
            valid = region is None and name is None
        elif kind == "passive":
            valid = region in REGIONS and name is None
        elif kind == "credible_threat":
            valid = name in ENABLED and region == self.catalog.get_descriptor(name)["region"]
        else:
            valid = False
        if not valid:
            raise ValueError("Assignment does not match an enabled course")
        return row

    def describe_assignment(self, assignment, env, selfplay_opponent=None):
        self.validate_assignment(assignment)
        self.validate_environment(env)
        kind, slot = assignment["opponent_type"], assignment["learner_slot"]
        if kind == "credible_threat":
            specs = build_worker_specs(self.catalog, assignment["opportunity_id"], slot, env)
        else:
            if kind == "selfplay":
                if not isinstance(selfplay_opponent, dict) or set(selfplay_opponent) != {"kind", "state_dict", "identity_sha256"} or \
                        selfplay_opponent["kind"] != "selfplay":
                    raise ValueError("Centrally selected frozen historical selfplay opponent required")
                opponent = copy.deepcopy(selfplay_opponent)
            else:
                opponent = dict(kind="passive", identity_sha256=_digest(PassiveOpponent().identity()))
            specs = dict(learner_slot=slot, opponent=opponent, setup_spec=None,
                reset_kwargs={"goal": assignment["region"]} if kind == "passive" else {},
                evidence_base={}, strict_reward_contract=True,
                reward_contract_version=INTERACTION_CONTRACT_VERSION)
        specs["evidence_base"]["complete_curriculum_assignment"] = copy.deepcopy(assignment)
        return specs


def load_complete_curriculum(path=DEFAULT_PATH, *, evidence_registry=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    cfg = _parse_config(raw)
    registry = Path(evidence_registry).resolve() if evidence_registry is not None else path.parent / cfg["evidence_registry_filename"]
    registry_raw = registry.read_bytes()
    record = _json(registry_raw)
    if not isinstance(record, dict) or not isinstance(record.get("opportunities"), list):
        raise ValueError("Native opportunity registry required")
    files = {}
    for row in record["opportunities"]:
        if not isinstance(row, dict) or not isinstance(row.get("evidence_file"), str):
            raise ValueError("Explicit native evidence file required")
        proof_path = (registry.parent / row["evidence_file"]).resolve()
        files[proof_path] = proof_path.read_bytes()
    curriculum = CompleteCurriculum(path, raw, registry, registry_raw, tuple(files.items()),
                                   load_opportunities(path.parent / "a1_complete_opportunities_v1_candidate.json"))
    curriculum.validate_source()
    curriculum._proofs()
    return curriculum


def _empty_totals():
    return dict(interaction_ticks=0, preparation_ticks=0, category_ticks={k: 0 for k in ("selfplay", "credible_threat", "passive")},
        primary_region_ticks={k: 0 for k in REGIONS}, attack_region_ticks={k: 0 for k in REGIONS},
        threat_mode_ticks={"single": 0, "continuous": 0}, common_start_threat_ticks=0,
        opportunity_ticks={name: 0 for name in ENABLED}, slot_interaction_ticks={s: 0 for s in SLOTS})


class CompleteCurriculumSchedule:
    """Central actual-time deficit scheduler with one uncommitted pair max."""
    def __init__(self, curriculum):
        self.curriculum = curriculum
        self.curriculum.require_complete_evidence()
        self.history, self.totals, self.pending = [], _empty_totals(), None
        # Exact weights /1200 jointly enforce 50/35/15, primary L/R/U,
        # and 25% continuous among threats, with only verified L->R enabled.
        self.weights = {"selfplay": 600, "attack:left": 60, "attack:right": 60, "attack:upper": 60,
                        "threat:single:left": 35, "threat:single:right": 140, "threat:single:upper": 140,
                        "threat:continuous:left": 105}
        self.group_ticks = {k: 0 for k in self.weights}

    @staticmethod
    def _pick(values, generator):
        return values[int(torch.randint(len(values), (1,), generator=generator))]

    def reserve_pair(self, generator):
        if self.pending is not None:
            raise ValueError("Previous slot pair must be recorded or whole boundary restored")
        if len(self.history) * 2 >= self.curriculum.config["max_stage_rounds"]:
            raise ValueError("Complete curriculum stage exhausted")
        total = max(self.totals["interaction_ticks"], 1)
        deficits = {k: weight * total - 1200 * self.group_ticks[k] for k, weight in self.weights.items()}
        best = max(deficits.values())
        group = self._pick([k for k in self.weights if deficits[k] == best], generator)
        if group == "selfplay":
            kind, region, name = "selfplay", None, None
        elif group.startswith("attack:"):
            kind, region, name = "passive", group.split(":")[1], None
        else:
            _, mode, region = group.split(":")
            candidates = [name for name in ENABLED if self.curriculum.catalog.get_descriptor(name)["region"] == region
                and self.curriculum.catalog.get_descriptor(name)["continuous"] == (mode == "continuous")]
            minimum = min(self.totals["opportunity_ticks"][name] for name in candidates)
            name = self._pick([n for n in candidates if self.totals["opportunity_ticks"][n] == minimum], generator)
            kind = "credible_threat"
        slots = SLOTS if int(torch.randint(2, (1,), generator=generator)) == 0 else tuple(reversed(SLOTS))
        self.pending = [dict(version=VERSION, pair_index=len(self.history), opponent_type=kind,
                             learner_slot=slot, region=region, opportunity_id=name) for slot in slots]
        return copy.deepcopy(self.pending)

    def _group(self, assignment):
        if assignment["opponent_type"] == "selfplay":
            return "selfplay"
        if assignment["opponent_type"] == "passive":
            return "attack:" + assignment["region"]
        mode = "continuous" if self.curriculum.catalog.get_descriptor(assignment["opportunity_id"])["continuous"] else "single"
        return "threat:" + mode + ":" + assignment["region"]

    def _apply(self, record):
        assignment = record["assignment"]
        total = sum(record["interaction_ticks"])
        group = self._group(assignment)
        self.group_ticks[group] += total
        totals = self.totals
        totals["interaction_ticks"] += total
        totals["preparation_ticks"] += sum(record["preparation_ticks"])
        totals["category_ticks"][assignment["opponent_type"]] += total
        for slot, ticks in zip(record["slots"], record["interaction_ticks"]):
            totals["slot_interaction_ticks"][slot] += ticks
        if assignment["opponent_type"] == "passive":
            totals["attack_region_ticks"][assignment["region"]] += total
        if assignment["opponent_type"] == "credible_threat":
            name = assignment["opportunity_id"]
            descriptor = self.curriculum.catalog.get_descriptor(name)
            mode = "continuous" if descriptor["continuous"] else "single"
            totals["threat_mode_ticks"][mode] += total
            totals["primary_region_ticks"][assignment["region"]] += total
            totals["opportunity_ticks"][name] += total
            if descriptor["start_type"] == "common_initial":
                totals["common_start_threat_ticks"] += total

    def record_pair(self, assignments, evidences):
        if self.pending is None or assignments != self.pending or not isinstance(evidences, (list, tuple)) or len(evidences) != 2:
            raise ValueError("Exact pending assignments and both completed evidences required")
        interaction, preparation = [], []
        for assignment, evidence in zip(assignments, evidences):
            self.curriculum.validate_assignment(assignment)
            if not isinstance(evidence, dict) or evidence.get("status") != "complete" or \
                    evidence.get("learner_slot") != assignment["learner_slot"] or \
                    evidence.get("complete_curriculum_assignment") != assignment:
                raise ValueError("Complete evidence must match its centrally reserved slot assignment")
            duration = _ticks(evidence.get("duration_s"), "interaction", positive=True)
            setup = _ticks(evidence.get("setup_sim_seconds"), "teacher setup")
            common = _ticks(evidence.get("common_preparation_sim_seconds"), "common preparation")
            match = _ticks(evidence.get("match_sim_seconds"), "match")
            charged = _ticks(evidence.get("charged_physical_seconds"), "charged")
            # A legal terminal event can occur inside the last 20ms action
            # interval. Preserve its exact 1ms native duration, not a rounded
            # decision tick, while checking the number of collector calls.
            if type(evidence.get("steps")) is not int or evidence["steps"] != (duration + 19) // 20 or \
                    duration + setup != match or match + common != charged or match > 60000:
                raise ValueError("Interaction/preparation/charged ticks do not reconcile")
            descriptor = (self.curriculum.catalog.get_descriptor(assignment["opportunity_id"])
                          if assignment["opponent_type"] == "credible_threat" else None)
            if setup and (descriptor is None or descriptor["start_type"] == "common_initial"):
                raise ValueError("Unannounced teacher preparation cannot count as common initial")
            interaction.append(duration)
            preparation.append(setup + common)
        assignment = {k: v for k, v in assignments[0].items() if k != "learner_slot"}
        record = dict(assignment=assignment, slots=[a["learner_slot"] for a in assignments],
                      interaction_ticks=interaction, preparation_ticks=preparation)
        self._apply(record)
        self.history.append(record)
        self.pending = None

    def state_dict(self):
        if self.pending is not None:
            raise ValueError("Cannot checkpoint an uncommitted pair; restore complete PPO boundary on failure")
        self.curriculum.validate_source()
        return dict(version=VERSION, curriculum_sha256=self.curriculum.source_sha256,
            registry_sha256=_sha(self.curriculum.registry_bytes), completed_rounds=2 * len(self.history),
            history=copy.deepcopy(self.history), totals=copy.deepcopy(self.totals),
            group_ticks=copy.deepcopy(self.group_ticks))

    def load_state_dict(self, state, expected_rounds):
        keys = {"version", "curriculum_sha256", "registry_sha256", "completed_rounds", "history", "totals", "group_ticks"}
        if not isinstance(state, dict) or set(state) != keys or state["version"] != VERSION or \
                state["curriculum_sha256"] != self.curriculum.source_sha256 or \
                state["registry_sha256"] != _sha(self.curriculum.registry_bytes) or \
                type(expected_rounds) is not int or expected_rounds < 0 or expected_rounds % 2 or \
                type(state["completed_rounds"]) is not int or state["completed_rounds"] != expected_rounds or \
                not isinstance(state["history"], list) or len(state["history"]) * 2 != expected_rounds or expected_rounds > 20000:
            raise ValueError("Invalid complete-curriculum checkpoint boundary")
        fresh = CompleteCurriculumSchedule(self.curriculum)
        for index, record in enumerate(state["history"]):
            if not isinstance(record, dict) or set(record) != {"assignment", "slots", "interaction_ticks", "preparation_ticks"} or \
                    not isinstance(record["assignment"], dict) or record["assignment"].get("pair_index") != index or \
                    record["slots"] not in (list(SLOTS), list(reversed(SLOTS))):
                raise ValueError("Malformed recorded slot pair")
            for slot in SLOTS:
                self.curriculum.validate_assignment(dict(record["assignment"], learner_slot=slot))
            total = max(fresh.totals["interaction_ticks"], 1)
            deficits = {k: weight * total - 1200 * fresh.group_ticks[k] for k, weight in fresh.weights.items()}
            if deficits[fresh._group(record["assignment"])] != max(deficits.values()):
                raise ValueError("Recorded task contradicts the interaction-deficit schedule")
            for key in ("interaction_ticks", "preparation_ticks"):
                vals = record[key]
                if not isinstance(vals, list) or len(vals) != 2 or any(type(v) is not int or
                        v < (1 if key == "interaction_ticks" else 0) or v > 61000 for v in vals):
                    raise ValueError("Malformed recorded physical tick counts")
            fresh._apply(record)
            fresh.history.append(copy.deepcopy(record))
        if _digest(fresh.totals) != _digest(state["totals"]) or _digest(fresh.group_ticks) != _digest(state["group_ticks"]):
            raise ValueError("Curriculum aggregate ledger does not match its complete pair history")
        self.history, self.totals, self.group_ticks, self.pending = fresh.history, fresh.totals, fresh.group_ticks, None
