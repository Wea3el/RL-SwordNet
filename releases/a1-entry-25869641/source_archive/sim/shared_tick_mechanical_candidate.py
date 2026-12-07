"""Opt-in candidate: preserve trusted same-tick match results plus common cost.

This is not the deployed reward contract, a new contact detector, a physical
limit relaxation or permission to train. Callers must supply the COMPLETE
original fault list, verified same-native-tick contact verdicts/hit agents and
full-native-state finiteness. The existing shared referee owns foul > hit.
The old mechanical policy owns the exact mechanical fault whitelist; unknown,
mixed hard, numerical and evidence faults still raise TrainingEnvironmentError.

No faults returns an ordinary shared-referee settlement, with zero safety cost
and explicit candidate identity. Pure mechanical faults end without a winner,
as before. A same-tick trusted win remains +/-1 match reward, while both receive
the independent .25 safety cost: RL rewards can be +.75/-1.25. This is NOT
accepted by shared_physical_reward_contract_v1 and must never be silently used
with it. Source validation belongs at load/reset or an explicit audit boundary,
not every fault-free 1ms tick. Native evidence and exploitation audits remain
necessary before adoption by BOTH policy families.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np

from . import foul_attribution, mechanical_stop, training_contacts
from .mechanical_stop import APPROVED_SAFETY_COST, MechanicalStopPolicy, load_mechanical_stop_policy
from .training_contacts import TrainingEnvironmentError, settle_training_tick


VERSION = "shared_tick_mechanical_candidate_v1"
SLOTS = ("a1", "a2")
ROOT = Path(__file__).resolve().parents[1]
_CONFIG = dict(schema_version=1, name=VERSION, status="offline_candidate_not_adopted",
    safety_cost_per_agent=APPROVED_SAFETY_COST,
    mechanical_fault_scope="existing_mechanical_stop_candidate_v1_complete_whitelist",
    priority=["hard_numerical_or_evidence_error", "trusted_foul", "trusted_target_first_touch"],
    simultaneous_mechanical_handling="preserve_trusted_match_result_and_add_common_cost",
    mechanical_attribution="none_common_cost", training_admission=False, live_runner_changed=False)


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate shared-tick candidate field: " + key)
        result[key] = value
    return result


def _same_types_and_values(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _same_types_and_values(value[key], item) for key, item in expected.items())
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _same_types_and_values(a, b) for a, b in zip(value, expected))
    return value == expected


def _parse(source):
    def nonfinite(value):
        raise ValueError("Nonfinite shared-tick candidate configuration: " + value)
    value = json.loads(source, object_pairs_hook=_unique, parse_constant=nonfinite)
    if not _same_types_and_values(value, _CONFIG):
        raise ValueError("Only the exact offline shared-tick candidate schema is supported")
    return value


def _finite_evidence(value, depth=0):
    if depth > 20:
        return False
    if isinstance(value, (bool, str)) or value is None:
        return True
    if isinstance(value, Real):
        return math.isfinite(float(value))
    if isinstance(value, dict):
        return all(isinstance(key, str) and _finite_evidence(item, depth+1)
                   for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return all(_finite_evidence(item, depth+1) for item in value)
    if isinstance(value, np.ndarray):
        return _finite_evidence(value.tolist(), depth+1)
    return False


def _error_snapshot(value, depth=0):
    """Malformed/lazy input must still leave a serializable hard-error record."""
    if depth > 20:
        return "<unverifiable diagnostic depth>"
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, Real):
        number = float(value)
        return number if math.isfinite(number) else repr(number)
    if isinstance(value, dict):
        return {str(key): _error_snapshot(item, depth+1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_error_snapshot(item, depth+1) for item in value]
    if isinstance(value, np.ndarray):
        return _error_snapshot(value.tolist(), depth+1)
    return repr(value)[:2048]


@dataclass(frozen=True)
class SharedTickMechanicalCandidate:
    source_path: Path
    source_bytes: bytes
    source_sha256: str
    implementation_sha256: str
    implementation_sources: tuple
    mechanical_policy: MechanicalStopPolicy

    def identity(self):
        return dict(policy_version=VERSION, status="offline_candidate_not_adopted",
            candidate_only=True, admitted_to_formal_comparison=False, training_admission=False,
            live_runner_changed=False, config_sha256=self.source_sha256,
            implementation_sha256=self.implementation_sha256,
            implementation_sources=dict(self.implementation_sources),
            configuration=_parse(self.source_bytes),
            mechanical_policy=self.mechanical_policy.identity(),
            shared_referee_rule_version=training_contacts.DEPLOYED_RULE_VERSION,
            reward_contract_compatibility="NOT shared_physical_reward_contract_v1; explicit candidate only",
            scope="common A1/A2 settlement candidate; no detection/physics/action changes")

    def validate_source(self):
        if self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Shared-tick candidate configuration changed after loading")
        _parse(self.source_bytes)
        self.mechanical_policy.validate_source()
        for name, digest in self.implementation_sources:
            if _sha((ROOT/name).read_bytes()) != digest:
                raise ValueError("Shared-tick candidate implementation changed after loading: " + name)
        return self

    def settle(self, faults, *, finite_native, tick, hit_agents=(), contact_verdicts=(),
               numerical_faults=(), evidence_errors=()):
        """Settle exactly one native tick; no hidden adoption or repeated I/O.

        ``finite_native`` covers qpos/qvel/qacc/ctrl/actuator force, not a trace
        subset. Event inputs must be concrete complete collections, not None or
        lazy generators. Stateful callers must prevent settling later ticks
        after this result terminates a round. Validate sources at reset.
        """
        inputs = dict(original_faults=faults, finite_native=finite_native, tick=tick,
                      hit_agents=hit_agents, contact_verdicts=contact_verdicts,
                      numerical_faults=numerical_faults, evidence_errors=evidence_errors)
        def hard(reason, *, status="evidence_error", source_settlement=None):
            raise TrainingEnvironmentError(dict(status=status, terminal=True, invalid=True,
                physics_tick=tick, winner=None, match_winner=None, valid_for_reward=False,
                match_reward=None, safety_cost=None, rl_reward=None, reason=reason,
                candidate_only=True, training_admission=False, live_runner_changed=False,
                policy_identity=self.identity(), original_inputs=_error_snapshot(inputs),
                source_settlement=source_settlement))

        if type(finite_native) is not bool:
            hard("full_native_finiteness_must_be_explicit_boolean")
        if not finite_native:
            hard("nonfinite_complete_native_state", status="numerical_fault")
        if any(not isinstance(value, (list, tuple)) for value in
               (faults, hit_agents, contact_verdicts, numerical_faults, evidence_errors)):
            hard("complete_concrete_event_collections_required")
        if not _finite_evidence(inputs):
            hard("nonfinite_or_unverifiable_settlement_evidence", status="numerical_fault")
        if any(not isinstance(value, str) or not value.strip() for value in
               (*numerical_faults, *evidence_errors)):
            hard("hard_fault_reasons_must_be_nonempty_strings")
        if numerical_faults or evidence_errors:
            hard("explicit_numerical_or_evidence_faults_take_priority",
                 status="numerical_fault" if numerical_faults else "evidence_error")
        mechanical_event = None
        if faults:
            # Deliberately do not filter/partition fault strings. Mixed or
            # unknown faults must fail this complete-list whitelist together.
            mechanical_event = self.mechanical_policy.settle(faults,
                finite_native=True, tick=tick, hit_agents=(), contact_verdicts=())
            if mechanical_event is None:
                hard("complete_fault_list_not_whitelisted_finite_mechanical_event")
        try:
            source = settle_training_tick(tick, contacts=contact_verdicts, hit_agents=hit_agents)
        except TrainingEnvironmentError as error:
            hard("shared_referee_rejected_numerical_or_evidence_validity",
                 status=error.details.get("status", "evidence_error"), source_settlement=error.details)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            hard("shared_referee_input_contract_error:" + str(error))
        match = dict(source["rl_reward"])
        cost = {slot: APPROVED_SAFETY_COST if mechanical_event is not None else 0. for slot in SLOTS}
        reward = {slot: match[slot]-cost[slot] for slot in SLOTS}
        result = copy.deepcopy(source)
        result.update(rule_version=VERSION, candidate_only=True, live_runner_changed=False,
            training_admission=False, invalid=False, valid_for_reward=True,
            policy_identity=self.identity(), source_settlement=copy.deepcopy(source),
            mechanical_event=copy.deepcopy(mechanical_event), original_faults=list(faults),
            contact_verdicts=copy.deepcopy(list(contact_verdicts)),
            match_result_status=source["status"], winner=source["match_winner"],
            match_reward=match, safety_cost=cost, rl_reward=reward,
            reward_sum=sum(reward.values()), zero_sum_reward=sum(reward.values()) == 0.,
            mechanical_safety_cost_attribution="none_common_cost",
            mechanical_responsible_owners=[],
            simultaneous_mechanical_event=bool(mechanical_event is not None and source["terminal"]))
        if mechanical_event is not None:
            result["terminal"] = True
            if not source["terminal"]:
                result["status"] = "mechanical_safety_stop"
        return result


def load_shared_tick_candidate(path, *, mechanical_policy=None):
    """Explicit load; absence is opt-out, never a default environment change."""
    path = Path(path).resolve()
    source = path.read_bytes()
    _parse(source)
    if mechanical_policy is None:
        mechanical_policy = load_mechanical_stop_policy(ROOT/"config/mechanical_stop_candidate_v1.json")
    if not isinstance(mechanical_policy, MechanicalStopPolicy):
        raise ValueError("The existing MechanicalStopPolicy whitelist is required")
    paths = [Path(__file__), Path(mechanical_stop.__file__), Path(training_contacts.__file__),
             Path(foul_attribution.__file__)]
    implementations = tuple((str(item.resolve().relative_to(ROOT)), _sha(item.read_bytes())) for item in paths)
    policy = SharedTickMechanicalCandidate(path, source, _sha(source), _sha(Path(__file__).read_bytes()),
                                           implementations, mechanical_policy)
    return policy.validate_source()
