"""Versioned A1 opponent exposure, not an action reward or a fencing policy.

The learner never receives the selected opponent type, reference plan, or
future clock. References request existing graph edges only when their OWN
actual-ready gate and mask permit them. A stalled reference is reported, not
teleported or silently replaced. All scoring remains in the shared environment.
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

VERSION = "a1_opponent_exposure_v1"
SLOTS = ("a1", "a2")
REGIONS = ("left", "right", "upper")
MAX_BYTES = 32768
REVIEWED_CHAINS = {"left": ((25, 0.), (1, 3.6), (26, 17.)),
                   "right": ((21, 0.), (3, 2.4), (24, 9.1)),
                   "upper": ((11, 0.), (5, 2.4), (13, 13.78))}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _parse(raw):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("Bounded exact curriculum JSON bytes required")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate curriculum key: " + key)
            result[key] = value
        return result
    value = json.loads(raw, object_pairs_hook=unique, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    fields = {"schema_version", "name", "status", "episode_s", "block_rounds",
              "selfplay_pairs", "stage_max_rounds", "stage_max_wall_seconds",
              "train_delays_s", "required_identity", "references"}
    if not isinstance(value, dict) or set(value) != fields or type(value["schema_version"]) is not int \
            or value["schema_version"] != 1 or value["status"] != "candidate_exposure_not_capability_admission":
        raise ValueError("Exact candidate curriculum schema 1 required")
    if not isinstance(value["name"], str) or not 1 <= len(value["name"]) <= 120:
        raise ValueError("Bounded curriculum name required")
    if value["episode_s"] != 60 or type(value["episode_s"]) not in (int, float) \
            or type(value["block_rounds"]) is not int or value["block_rounds"] != 48 \
            or type(value["selfplay_pairs"]) is not int or value["selfplay_pairs"] != 18:
        raise ValueError("This version requires 60-second rounds and the 36/6/6 exposure block")
    if type(value["stage_max_rounds"]) is not int or value["stage_max_rounds"] != 96 \
            or type(value["stage_max_wall_seconds"]) is not int or value["stage_max_wall_seconds"] != 7200:
        raise ValueError("This candidate stage is bounded to 96 rounds / 7200 wall seconds per run")
    delays = value["train_delays_s"]
    if not isinstance(delays, list) or not delays or len(delays) > 8 \
            or any(not _finite(x) or not 0 <= x <= 5 or abs(x/.02-round(x/.02)) > 1e-8 for x in delays) \
            or len(set(delays)) != len(delays):
        raise ValueError("Unique bounded 20-ms training delays required")
    required = value["required_identity"]
    if not isinstance(required, dict) or set(required) != {
            "package_manifest_sha256", "attack_patch_sha256", "action_subset_sha256",
            "contact_profile_sha256", "mechanical_stop_policy_sha256"} \
            or any(not isinstance(x, str) or len(x) != 64 or any(c not in "0123456789abcdef" for c in x)
                   for x in required.values()):
        raise ValueError("Exact source identities required")
    refs = value["references"]
    if not isinstance(refs, dict) or set(refs) != set(REGIONS):
        raise ValueError("Left, right and upper reference attacks required")
    for region, spec in refs.items():
        if not isinstance(spec, dict) or set(spec) != {"name", "initial_node", "chain", "provenance"} \
                or spec["name"] != region or not isinstance(spec["initial_node"], str):
            raise ValueError("Exact named reference specification required")
        chain = spec["chain"]
        if not isinstance(chain, list) or len(chain) != 3:
            raise ValueError("Reference requires explicit preparation, attack and recovery")
        previous = -1.
        for edge in chain:
            if not isinstance(edge, dict) or set(edge) != {"action_id", "not_before_s"} \
                    or type(edge["action_id"]) is not int or not 1 <= edge["action_id"] < 35 \
                    or not _finite(edge["not_before_s"]) or edge["not_before_s"] < previous \
                    or abs(edge["not_before_s"]/.02-round(edge["not_before_s"]/.02)) > 1e-8:
                raise ValueError("Ordered existing edges at finite 20-ms clocks required")
            previous = edge["not_before_s"]
        if tuple((e["action_id"], e["not_before_s"]) for e in chain) != REVIEWED_CHAINS[region]:
            raise ValueError("Curriculum v1 binds only the three reviewed reference chains")
        evidence = spec["provenance"]
        if not isinstance(evidence, dict) or set(evidence) != {"summary_path", "summary_sha256", "scope"} \
                or not all(isinstance(x, str) and x for x in evidence.values()) \
                or len(evidence["summary_sha256"]) != 64 \
                or any(c not in "0123456789abcdef" for c in evidence["summary_sha256"]):
            raise ValueError("Explicit reference provenance required")
    return value


@dataclass(frozen=True)
class Curriculum:
    source_bytes: bytes
    source_path: Path | None = None

    @property
    def source_sha256(self):
        return _sha(self.source_bytes)

    def validate_source(self):
        if self.source_path is not None and self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Curriculum changed after loading")
        _parse(self.source_bytes)
        return self

    @property
    def config(self):
        self.validate_source()
        return _parse(self.source_bytes)

    @property
    def references(self):
        return self.config["references"]

    def identity(self):
        cfg = self.config
        return dict(version=VERSION, curriculum_sha256=self.source_sha256,
                    implementation_sha256=_sha(Path(__file__).read_bytes()),
                    config=cfg, learner_reward_changed=False,
                    opponent_labels_in_learner_observation=False,
                    training_method="75% historical selfplay; 12.5% reference attack; 12.5% passive public-target practice",
                    schedule="shuffle 24 two-slot pairs per 48-round block; RNG/state checkpointed",
                    certification="exposure design only; no learned attack/defence or final adoption claim")

    def validate_environment(self, env):
        cfg, identity = self.config, env.identity()
        expected = cfg["required_identity"]
        observed = dict(package_manifest_sha256=identity.get("package_manifest_sha256"),
            attack_patch_sha256=identity.get("attack_patch", {}).get("patch_sha256"),
            action_subset_sha256=identity.get("action_subset", {}).get("subset_sha256"),
            contact_profile_sha256=identity.get("contact_candidate", {}).get("profile_sha256"),
            mechanical_stop_policy_sha256=identity.get("mechanical_stop_policy", {}).get("config_sha256"))
        if observed != expected or identity.get("episode_s") != cfg["episode_s"]:
            raise ValueError("Curriculum requires its exact reviewed graph/physics/safety/60-second identity")
        allowed = set(identity["action_subset"]["effective_action_ids"])
        for spec in cfg["references"].values():
            bind_reference(spec, env.node_names, env.action_names, env.catalog, allowed)

    def validate_budget(self, completed_rounds, requested_rounds, episode_s, episodes_per_update, max_wall_seconds):
        cfg = self.config
        if episode_s != cfg["episode_s"] or episodes_per_update != 2:
            raise ValueError("Curriculum requires 60-second rounds and two-slot update pairs")
        if completed_rounds + requested_rounds > cfg["stage_max_rounds"] \
                or max_wall_seconds > cfg["stage_max_wall_seconds"]:
            raise ValueError("Curriculum stage budget exceeded; review a new explicit stage")


def load_curriculum(path):
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Expected bounded curriculum JSON file")
    return Curriculum(path.read_bytes(), path).validate_source()


def bind_reference(spec, node_names, action_names, catalog, allowed=None):
    """Validate explicit graph connectivity; no shortest-path bridge is added."""
    node = spec["initial_node"]
    if node not in node_names or node != catalog["initial_guard"]:
        raise ValueError("Reference must start at the shared initial node")
    result = copy.deepcopy(spec)
    for index, edge in enumerate(result["chain"]):
        action = edge["action_id"]
        if action >= len(action_names) or (allowed is not None and action not in allowed):
            raise ValueError("Reference action is unavailable in the selected graph")
        row = catalog["actions"][action_names[action]]
        if row["start_guard"] != node:
            raise ValueError("Disconnected reference; no implicit bridge permitted")
        if row["kind"] != ("attack" if index == 1 else "transition"):
            raise ValueError("Reference must explicitly prepare, attack and recover")
        edge.update(start_node=node, end_node=row["end_guard"],
                    duration_s=float(row["knot_time_s"][-1]-row["knot_time_s"][0]))
        node = row["end_guard"]
    if node != spec["initial_node"]:
        raise ValueError("Reference must include its explicit recovery to the initial node")
    return result


class CurriculumSchedule:
    """Serializable balanced deck; does not alter either player's action mask."""
    def __init__(self, curriculum):
        self.curriculum = curriculum
        self.block_index, self.cursor, self.rounds_drawn, self.deck = -1, 0, 0, []

    def _refill(self, generator):
        cfg = self.curriculum.config
        pairs = [("selfplay", None)] * cfg["selfplay_pairs"]
        pairs += [("reference_attack", r) for r in REGIONS]
        pairs += [("passive", r) for r in REGIONS]
        self.deck = []
        for index in torch.randperm(len(pairs), generator=generator).tolist():
            kind, region = pairs[index]
            slots = SLOTS if int(torch.randint(2, (1,), generator=generator)) == 0 else tuple(reversed(SLOTS))
            delay = (cfg["train_delays_s"][int(torch.randint(len(cfg["train_delays_s"]), (1,), generator=generator))]
                     if kind == "reference_attack" else 0.)
            for slot in slots:
                self.deck.append(dict(opponent_type=kind, learner_slot=slot,
                    reference_name=region if kind == "reference_attack" else None,
                    goal=region if kind == "passive" else None, start_delay_s=delay))
        self.block_index += 1
        self.cursor = 0

    def next(self, generator):
        if self.rounds_drawn >= self.curriculum.config["stage_max_rounds"]:
            raise ValueError("Curriculum stage exhausted")
        if self.cursor == len(self.deck):
            self._refill(generator)
        selected = copy.deepcopy(self.deck[self.cursor])
        self.cursor += 1
        self.rounds_drawn += 1
        return selected

    def state_dict(self):
        return dict(version=VERSION, block_index=self.block_index, cursor=self.cursor,
                    rounds_drawn=self.rounds_drawn, deck=copy.deepcopy(self.deck))

    def load_state_dict(self, state, expected_rounds):
        if not isinstance(state, dict) or set(state) != {"version", "block_index", "cursor", "rounds_drawn", "deck"} \
                or state["version"] != VERSION or any(type(state[k]) is not int for k in ("block_index", "cursor", "rounds_drawn")) \
                or state["rounds_drawn"] != expected_rounds or not 0 <= expected_rounds <= self.curriculum.config["stage_max_rounds"]:
            raise ValueError("Invalid curriculum checkpoint boundary")
        deck = state["deck"]
        if expected_rounds == 0:
            if state != dict(version=VERSION, block_index=-1, cursor=0, rounds_drawn=0, deck=[]):
                raise ValueError("Invalid empty curriculum state")
        else:
            if not isinstance(deck, list) or len(deck) != 48 or not 1 <= state["cursor"] <= 48 \
                    or state["block_index"] != (expected_rounds-1)//48 \
                    or state["cursor"] != (expected_rounds-1)%48+1:
                raise ValueError("Curriculum deck/cursor does not match completed rounds")
            counts = Counter()
            for row in deck:
                if not isinstance(row, dict) or set(row) != {"opponent_type", "learner_slot", "reference_name", "goal", "start_delay_s"}:
                    raise ValueError("Malformed curriculum deck entry")
                kind, slot, ref, goal, delay = (row[k] for k in ("opponent_type", "learner_slot", "reference_name", "goal", "start_delay_s"))
                if slot not in SLOTS or kind not in ("selfplay", "reference_attack", "passive"):
                    raise ValueError("Unknown curriculum role/type")
                if kind == "reference_attack":
                    if ref not in REGIONS or goal is not None or delay not in self.curriculum.config["train_delays_s"]:
                        raise ValueError("Invalid reference schedule")
                    counts[(kind, slot, ref)] += 1
                elif kind == "passive":
                    if goal not in REGIONS or ref is not None or delay != 0.:
                        raise ValueError("Invalid public-target passive schedule")
                    counts[(kind, slot, goal)] += 1
                else:
                    if ref is not None or goal is not None or delay != 0.:
                        raise ValueError("Invalid selfplay schedule")
                    counts[(kind, slot, None)] += 1
            expected = Counter({("selfplay", s, None): 18 for s in SLOTS})
            expected.update({(kind, s, r): 1 for kind in ("reference_attack", "passive") for s in SLOTS for r in REGIONS})
            if counts != expected:
                raise ValueError("Curriculum deck is not the declared balanced exposure block")
            for index in range(0, 48, 2):
                left, right = deck[index:index+2]
                if left["learner_slot"] == right["learner_slot"] or any(left[k] != right[k] for k in left if k != "learner_slot"):
                    raise ValueError("Curriculum update must contain a matching two-slot pair")
        self.block_index, self.cursor, self.rounds_drawn = (state[k] for k in ("block_index", "cursor", "rounds_drawn"))
        self.deck = copy.deepcopy(deck)


@dataclass(frozen=True)
class ReferenceDecision:
    action: int


class PassiveOpponent:
    def act(self, observation, **kwargs):
        return ReferenceDecision(0)

    def identity(self):
        return dict(version=VERSION, opponent_type="passive", control="hold current reference; no commands")

    def diagnostics(self):
        return dict(opponent_type="passive")


class ReferenceOpponent:
    """One explicit attack cycle. Create a NEW instance for each round.

    Scheduled clocks are lower bounds, never deadlines. If an edge starts late,
    later clocks are shifted by that delay rather than compressed. Readiness
    blocking remains part of the physical match and is visible in diagnostics.
    """
    def __init__(self, spec, node_names, action_names, *, catalog=None, start_delay_s=0.):
        if not _finite(start_delay_s) or not 0 <= start_delay_s <= 10. \
                or abs(start_delay_s/.02-round(start_delay_s/.02)) > 1e-8:
            raise ValueError("Finite 20-ms reference delay in [0,10] required")
        if catalog is None:
            if not all("start_node" in e and "end_node" in e for e in spec["chain"]):
                raise ValueError("Pass a catalog or an explicitly bound reference")
            self.spec = copy.deepcopy(spec)
        else:
            self.spec = bind_reference(spec, node_names, action_names, catalog)
        self.node_names, self.action_names = tuple(node_names), tuple(action_names)
        self.start_delay_s = float(start_delay_s)
        self.index, self.active, self.clock_shift = 0, False, self.start_delay_s
        self.requests, self.events = [], []
        self.last_time_s, self.waiting_ready_steps = None, 0

    def identity(self):
        return dict(version=VERSION, opponent_type="reference_attack", reference=self.spec,
                    start_delay_s=self.start_delay_s, observes="own actual node/ready/mask and own round clock only")

    def diagnostics(self):
        return dict(opponent_type="reference_attack", requests=copy.deepcopy(self.requests),
                    events=copy.deepcopy(self.events), completed=self.index == len(self.spec["chain"]),
                    waiting_ready_steps=self.waiting_ready_steps, clock_shift_s=self.clock_shift,
                    pending_index=self.index, active=self.active)

    def act(self, observation, **kwargs):
        now = observation["time_s"]
        if not _finite(now) or now < 0 or (self.last_time_s is not None and now < self.last_time_s):
            raise ValueError("Reference clock invalid or reset without a fresh controller")
        self.last_time_s = now
        mask = np.asarray(observation["mask"])
        if mask.dtype.kind != "b" or mask.shape != (len(self.action_names),) or not mask[0]:
            raise ValueError("Reference requires the actual Boolean graph mask")
        ready = observation["ready"]
        if not isinstance(ready, (bool, np.bool_)):
            raise ValueError("Reference requires Boolean actual readiness")
        ready = bool(ready and observation["action_idx"] == 0)
        if self.index == len(self.spec["chain"]):
            return ReferenceDecision(0)
        edge = self.spec["chain"][self.index]
        if self.active and ready:
            if observation["node_idx"] != self.node_names.index(edge["end_node"]):
                raise ValueError("Reference finished at wrong node; no bridge allowed")
            self.events.append(dict(event="completed_actual_ready", time_s=float(now), action_id=edge["action_id"]))
            self.index += 1
            self.active = False
            if self.index == len(self.spec["chain"]):
                return ReferenceDecision(0)
            edge = self.spec["chain"][self.index]
        if not ready:
            self.waiting_ready_steps += 1
            return ReferenceDecision(0)
        if observation["node_idx"] != self.node_names.index(edge["start_node"]):
            raise ValueError("Reference at wrong start node; no bridge allowed")
        if not mask[edge["action_id"]]:
            raise ValueError("Actual ready mask rejects reference edge")
        scheduled = float(edge["not_before_s"]) + self.clock_shift
        if now + 1e-9 < scheduled:
            return ReferenceDecision(0)
        delay = max(0., float(now)-scheduled)
        self.requests.append(dict(action_id=edge["action_id"], time_s=float(now),
                                  scheduled_s=scheduled, readiness_delay_s=delay))
        self.clock_shift += delay
        self.active = True
        return ReferenceDecision(edge["action_id"])
