"""Spawned, bounded complete-round collection; the parent alone owns PPO.

This changes collection throughput, not the referee, reward, control period or
action graph. Jobs are prepared centrally before collection. Each job carries
its exact actor/opponent and independent RNG stream, so worker completion order
cannot choose the next opponent or affect another round's sampling. Only a full
ordered batch is returned; a failed/cancelled round is never resampled.

The caller must retain its previous completed-update checkpoint until both
collection and the central optimizer update succeed. RNG states returned here
belong to individual round streams, not the old serial shared-generator scheme.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import importlib
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
import torch

from .a1_graph_policy import GraphEncoder, GraphPolicy
from .a1_encoder_factory import encoder_from_metadata
from .a1_failure_details import (OperationalRolloutFailure, add_secondary,
    attach_failure, bounded, describe_failure, operational_report,
    UnconfirmedWorkerInterruption, unconfirmed_report)
from .a1_graph_train import (InvalidRound, TrainingInterrupted, SLOTS, _build_encoder,
                             _digest, _env_identity, _json_atomic, _source_identity, collect_round,
                             weights_sha)


PARALLEL_VERSION = "a1_spawn_complete_round_batch_v1"
RNG_VERSION = "independent_explicit_round_streams_v1"
ISOLATION_FACTORY = "sim.a1_isolation_candidate:make_graph_env"
REBUILD_VERSION = "verified_new_environment_after_discard_v1"


@dataclass(frozen=True)
class RolloutWorkerConfig:
    scene: str
    env_kwargs: dict
    policy_metadata: dict
    expected_env_identity: dict
    env_factory: str = "sim.a1_action_subset:SubsetA1GraphEnv"
    cpu_threads: int = 1
    expected_source_identity: dict | None = None
    isolation_rebuild_counters: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RoundJob:
    round_index: int
    update_index: int
    learner_slot: str
    learner_state: dict
    learner_weights_sha256: str
    opponent: dict
    generator_states: dict
    deadline: float
    rng_seed: int
    evidence_base: dict = field(default_factory=dict)
    evidence_path: str | None = None
    reset_kwargs: dict = field(default_factory=dict)
    runtime_rng_state: dict | None = None
    strict_reward_contract: bool = False
    setup_spec: dict | None = None
    reward_contract_version: str | None = None
    bootstrap_safety_truncation: bool = False


@dataclass
class RoundResult:
    round_index: int
    update_index: int
    rows: list
    evidence: dict
    generator_states: dict
    runtime_rng_state: dict
    worker_index: int
    worker_pid: int


class ParallelRolloutFailure(InvalidRound):
    """No rows from the pending batch may be used after this exception."""

    def __init__(self, message, *, failure=None):
        super().__init__(message)
        self.failure = failure


def _resolve(name):
    if not isinstance(name, str) or name.count(":") != 1:
        raise ValueError("An importable module:attribute factory is required")
    module, attribute = name.split(":")
    value = importlib.import_module(module)
    for part in attribute.split("."):
        value = getattr(value, part)
    if not callable(value):
        raise ValueError("Factory must be callable")
    return value


def _policy(metadata):
    # Construction consumes random weights that are immediately replaced by
    # assigned weights. It must not consume the round's ambient RNG stream.
    with torch.random.fork_rng(devices=[]):
        policy = GraphPolicy(encoder_from_metadata(metadata["encoder"]),
                             hidden_size=metadata["hidden_size"],
                             decision_dt=metadata["decision_dt"],
                             departure_hazard=metadata["initial_departure_hazard"]).cpu().eval()
    if policy.metadata() != metadata:
        raise ValueError("Exact current policy metadata is required")
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy


def _capture_runtime_rng():
    numpy_state = np.random.get_state()
    return dict(version=RNG_VERSION, python=random.getstate(), torch=torch.get_rng_state().clone(),
                numpy=[numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]])


def _peak_rss_kib():
    try:
        import resource
        maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(maximum / 1024 if sys.platform == "darwin" else maximum)
    except ImportError:
        return None


def _restore_runtime_rng(job):
    if job.runtime_rng_state is None:
        random.seed(job.rng_seed)
        np.random.seed(job.rng_seed % (2 ** 32))
        torch.manual_seed(job.rng_seed)
        return
    state = job.runtime_rng_state
    if set(state) != {"version", "python", "torch", "numpy"} or state["version"] != RNG_VERSION:
        raise ValueError("Explicit compatible runtime RNG state required")
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32),
                         *numpy_state[2:]))
    torch.set_rng_state(state["torch"])


def make_round_generators(seed):
    """Central deterministic per-round seeds, independent of worker assignment."""
    if type(seed) is not int or not 0 <= seed < 2 ** 63 - 203:
        raise ValueError("Nonnegative bounded integer round seed required")
    return {name: torch.Generator().manual_seed(seed + offset).get_state().clone()
            for name, offset in (("learner_a1", 101), ("learner_a2", 102),
                                 ("opponent_a1", 201), ("opponent_a2", 202))}


def _validate_job(job):
    if not isinstance(job, RoundJob) or type(job.round_index) is not int or job.round_index < 0 \
            or type(job.update_index) is not int or job.update_index < 1:
        raise ValueError("Nonnegative round index and positive update index required")
    if job.learner_slot not in SLOTS or type(job.strict_reward_contract) is not bool:
        raise ValueError("Explicit learner slot and Boolean reward-contract switch required")
    if type(job.bootstrap_safety_truncation) is not bool:
        raise ValueError("Safety-prefix bootstrap option must be an explicit Boolean")
    if job.bootstrap_safety_truncation:
        from .a1_reward_contract import TIMED_CONTRACT_VERSION
        if job.strict_reward_contract is not True or job.reward_contract_version != TIMED_CONTRACT_VERSION:
            raise ValueError("Safety-prefix bootstrap requires the explicit strict timed reward contract")
    if job.reward_contract_version is not None:
        from .a1_reward_contract import SUPPORTED_CONTRACT_VERSIONS
        if not job.strict_reward_contract or not isinstance(job.reward_contract_version, str) \
                or job.reward_contract_version not in SUPPORTED_CONTRACT_VERSIONS:
            raise ValueError("Explicit supported reward contract requires strict validation")
    if type(job.rng_seed) is not int or not 0 <= job.rng_seed < 2 ** 63:
        raise ValueError("A bounded per-round seed is required")
    if isinstance(job.deadline, bool) or not isinstance(job.deadline, (float, int)) \
            or not math.isfinite(job.deadline):
        raise ValueError("Finite monotonic deadline required")
    expected_generators = {"learner_a1", "learner_a2", "opponent_a1", "opponent_a2"}
    if set(job.generator_states) != expected_generators:
        raise ValueError("Exactly four explicit policy sampling RNG streams required")
    if not isinstance(job.opponent, dict) or not isinstance(job.reset_kwargs, dict) \
            or not isinstance(job.evidence_base, dict):
        raise ValueError("Serializable explicit opponent/reset/evidence dictionaries required")
    if job.setup_spec is not None and (not isinstance(job.setup_spec, dict)
            or set(job.setup_spec) != {"factory", "kwargs"}
            or not isinstance(job.setup_spec["kwargs"], dict)):
        raise ValueError("Round setup requires explicit factory and kwargs")


def _isolation_policy_identity(config):
    if config is None or config.expected_env_identity.get("factory") != ISOLATION_FACTORY:
        return None
    value = config.expected_env_identity.get("fault_isolation_candidate", {})
    identity, limits = value.get("policy_identity"), value.get("operational_limits")
    if not isinstance(identity, dict) or config.expected_env_identity.get("round_isolation_policy") != identity or limits != {
            "max_consecutive_empty_batches": 3, "max_consecutive_rebuilds": 3}:
        raise InvalidRound("Explicit source-bound isolation identity and experiment limits required")
    return identity


def _validated_isolation_discard(evidence, config):
    from .round_isolation import validate_isolation_info
    expected = _isolation_policy_identity(config)
    if expected is None:
        raise InvalidRound("Round isolation is not enabled for this factory")
    terminal = evidence.get("termination", {})
    record = validate_isolation_info(terminal)
    if (record.get("disposition") != "discard_episode" or record.get("policy_identity") != expected
            or terminal.get("status") != "isolated_round_discard"
            or evidence.get("learning_mode") != "isolated_round_discard"
            or evidence.get("learning_eligible") is not False
            or evidence.get("requires_environment_rebuild") is not True
            or any(name in evidence for name in ("bootstrap_value", "bootstrap_features", "bootstrap_source"))):
        raise InvalidRound("Whole-round discard lacks exact nonlearning isolation evidence")
    _validated_isolation_accounting(evidence, record)
    return record


def _validated_isolation_accounting(evidence, record):
    """Bind charged time to the stopped native clock and one proven rebuild."""
    def number(value):
        return type(value) in (int,float) and math.isfinite(value) and value >= 0.
    def same(left,right):
        return number(left) and number(right) and abs(left-right)<=1e-8
    frame=record["evidence"]
    original=frame["native_tick"]*.001
    accounting=evidence.get("physical_accounting")
    if (not isinstance(accounting,dict) or accounting.get("exact") is not True
            or not same(frame["native_time_s"],original)
            or not same(accounting.get("final_native_clock_s"),original)):
        raise InvalidRound("Isolation physical account must match the stopped native clock including preparation")
    proof=evidence.get("environment_rebuild")
    if proof is None:
        if (not same(accounting.get("measured_physical_seconds"),original)
                or any(accounting.get(key,0.) != 0. for key in
                       ("rebuild_initialization_physical_seconds",))):
            raise InvalidRound("Unrebuilt discard physical account differs from its stopped native frame")
        return original
    if not isinstance(proof,dict) or proof.get("success") is not True:
        raise InvalidRound("Unconfirmed rebuild cannot support exact physical accounting")
    initialization=proof.get("initialization_physical_seconds")
    if (not number(initialization) or initialization>2.
            or not same(accounting.get("round_measured_physical_seconds"),original)
            or not same(accounting.get("rebuild_initialization_physical_seconds"),initialization)
            or not same(accounting.get("measured_physical_seconds"),original+initialization)):
        raise InvalidRound("Discard plus rebuild physical account is missing, undercounted or double-counted")
    return original+initialization


def _valid_learning_rows(result, job, config=None):
    """A complete censored timed match is evidence, not an empty PPO batch.

    Legacy jobs still require one row per actual choice. Only the explicit
    timed contract can return no learning rows for an unresolved safety stop;
    the round remains fully accounted and cannot be disguised as a draw.
    """
    from .a1_reward_contract import TIMED_CONTRACT_VERSION
    evidence = result.evidence
    terminal = evidence.get("termination", {})
    if _isolation_policy_identity(config) is not None:
        if job is None or job.strict_reward_contract is not True or job.reward_contract_version != TIMED_CONTRACT_VERSION:
            return False
        mode = evidence.get("learning_mode")
        if mode == "isolated_round_discard":
            try:
                _validated_isolation_discard(evidence, config)
                proof = evidence.get("environment_rebuild", {})
                counters = evidence.get("isolation_worker_state", {})
                return (result.rows == [] and evidence.get("status") == "complete"
                    and proof.get("version") == REBUILD_VERSION and proof.get("success") is True
                    and proof.get("old_environment_closed") is True
                    and proof.get("fresh_object_verified") is True and proof.get("finite_reset_observations") is True
                    and proof.get("finite_native_state") is True
                    and proof.get("environment_identity_sha256") == _digest(config.expected_env_identity)
                    and proof.get("source_identity_sha256") == _digest(config.expected_source_identity)
                    and proof.get("encoder_metadata") == config.policy_metadata["encoder"]
                    and type(proof.get("initialization_physical_seconds")) in (int,float)
                    and math.isfinite(proof["initialization_physical_seconds"])
                    and 0 <= proof["initialization_physical_seconds"] <= 2.
                    and type(counters.get("consecutive")) is int and 1 <= counters["consecutive"] <= 3
                    and type(counters.get("total")) is int and counters["total"] >= counters["consecutive"])
            except (ValueError, TypeError, KeyError, AttributeError, InvalidRound):
                return False
        if mode == "complete_match_no_choice":
            return (result.rows == [] and evidence.get("status") == "complete"
                and evidence.get("learning_eligible") is False and evidence.get("complete_match") is True
                and evidence.get("decision_count") == 0 and evidence.get("decisions") == []
                and terminal.get("status") == "timed_complete" and terminal.get("invalid") is not True
                and evidence.get("requires_environment_rebuild", False) is False)
        if ("round_isolation" in terminal or terminal.get("status")=="safety_aborted"
                or evidence.get("learning_mode") in ("safety_truncated_bootstrap","safety_truncated_no_choice","safety_excluded_full_match_mode")
                or "prefix_boundary" in evidence or "prefix_boundary_version" in evidence):
            # Require the new proof even when the entire record was removed.
            # Merely carrying valid-looking legacy boundary flags is not an
            # authorization for this candidate's bootstrap/exclusion path.
            try:
                from .round_isolation import validate_isolation_info
                record=validate_isolation_info(terminal)
                if record.get("policy_identity") != _isolation_policy_identity(config) or record.get("disposition") != "keep_prefix":
                    return False
            except (ValueError, TypeError, KeyError, AttributeError):
                return False
    previous_source = "frozen_rollout_critic_on_previous_trusted_control_observation"
    previous_boundary = ("prefix_boundary" in evidence or "prefix_boundary_version" in evidence
                         or evidence.get("bootstrap_source") == previous_source)

    def previous_boundary_valid(*, with_rows):
        """Check the new, earlier learning boundary without changing old jobs."""
        from .a1_safe_prefix import VERSION as PREFIX_VERSION

        def number(value):
            return (not isinstance(value, (bool, np.bool_))
                    and isinstance(value, (int, float, np.integer, np.floating))
                    and math.isfinite(float(value)))

        def close(left, right):
            return number(left) and number(right) and abs(float(left)-float(right)) <= 1e-8

        try:
            if (evidence.get("prefix_boundary") != "previous_control_observation"
                    or evidence.get("prefix_boundary_version") != PREFIX_VERSION
                    or terminal.get("original_candidate_status") != "sword_arm_safety_cutoff"
                    or terminal.get("status") != "safety_aborted"
                    or terminal.get("terminal") is not True
                    or terminal.get("valid_for_learning") is not False
                    or any(terminal.get(key) for key in ("invalid", "numerical_fault", "evidence_fault"))
                    or terminal.get("winner") is not None or terminal.get("match_winner") is not None):
                return False
            reset, setup, duration, valid_duration, excluded = (evidence.get(key) for key in
                ("reset_observation_time_s", "setup_sim_seconds", "duration_s",
                 "valid_prefix_duration_s", "excluded_control_seconds"))
            if (not all(number(value) for value in (reset, setup, duration, valid_duration, excluded))
                    or reset < 0 or setup < 0 or duration <= 0 or valid_duration < 0
                    or not 0 < excluded <= .020000001
                    or not close(duration, valid_duration+excluded)):
                return False
            initial, cutoff, stopped = reset+setup, reset+setup+valid_duration, reset+setup+duration
            interval = evidence.get("excluded_control_interval", {})
            if (not isinstance(interval, dict)
                    or not close(interval.get("start_s"), cutoff)
                    or not close(interval.get("end_s"), stopped)
                    or any(interval.get(key) is not False for key in
                        ("observations_used_for_learning", "rewards_used_for_learning", "scoring_used_for_learning"))
                    or not close(terminal.get("match_time_s", terminal.get("time_s")), stopped)
                    or not close(evidence.get("match_sim_seconds"), stopped-reset)):
                return False
            end_tick, end_native = terminal.get("tick"), terminal.get("time_s")
            elapsed_ticks = round(excluded/.001)
            if (type(end_tick) is not int or end_tick < 1 or not close(end_native, end_tick*.001)
                    or not close(excluded, elapsed_ticks*.001)):
                return False
            if not with_rows:
                return True
            if (evidence.get("bootstrap_source") != previous_source
                    or evidence.get("bootstrap_is_observed_future") is not False
                    or not close(evidence.get("bootstrap_time_s"), cutoff)
                    or evidence.get("bootstrap_native_tick") != end_tick-elapsed_ticks
                    or type(evidence.get("bootstrap_native_tick")) is not int
                    or not close(evidence.get("bootstrap_native_time_s"), end_native-excluded)):
                return False
            previous_end = None
            for row, decision in zip(result.rows, evidence["decisions"]):
                if not isinstance(row, dict) or not isinstance(decision, dict):
                    return False
                start, elapsed = row.get("start_s"), row.get("duration_s")
                if (not number(start) or not number(elapsed) or elapsed <= 0
                        or start < initial-1e-8 or start >= cutoff-1e-8
                        or start+elapsed > cutoff+1e-8
                        or (previous_end is not None and not close(start, previous_end))
                        or not close(decision.get("time_s"), start)
                        or decision.get("action") != row.get("action")
                        or decision.get("mask") != row.get("mask")):
                    return False
                reward, match, cost = (row.get(key) for key in
                    ("discounted_reward", "discounted_match_reward", "discounted_safety_cost"))
                if (not all(number(row.get(key)) for key in
                        ("return", "old_value", "old_log_prob"))
                        or not all(number(value) for value in (reward, match, cost))
                        or cost < 0 or not close(reward, match-cost)):
                    return False
                previous_end = start+elapsed
            return previous_end is not None and close(previous_end, cutoff)
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    prefix = (getattr(job, "bootstrap_safety_truncation", False) is True and
        job.strict_reward_contract is True and job.reward_contract_version == TIMED_CONTRACT_VERSION and
        evidence.get("learning_eligible") is True and
        evidence.get("learning_mode") == "safety_truncated_bootstrap" and
        evidence.get("complete_match") is False and
        terminal.get("status") == "safety_aborted" and terminal.get("valid_for_learning") is False)
    if prefix:
        value, count = evidence.get("bootstrap_value"), evidence.get("decision_count")
        return (type(value) in (int, float) and math.isfinite(value) and
            isinstance(result.rows, list) and bool(result.rows) and type(count) is int and
            count == len(result.rows) and isinstance(evidence.get("decisions"), list) and
            len(evidence["decisions"]) == count and
            (not previous_boundary or previous_boundary_valid(with_rows=True)))
    if terminal.get("status") == "safety_aborted" and evidence.get("learning_eligible") is True:
        return False  # Never let a malformed or unauthorized prefix use the ordinary-row fallback.
    excluded = (job.strict_reward_contract is True and
        job.reward_contract_version == TIMED_CONTRACT_VERSION and
        evidence.get("learning_eligible") is False and
        evidence.get("termination", {}).get("status") == "safety_aborted" and
        evidence.get("termination", {}).get("valid_for_learning") is False)
    if excluded:
        count = evidence.get("decision_count")
        excluded_count = evidence.get("excluded_real_decisions")
        return (result.rows == [] and type(count) is int and count >= 0 and
            type(excluded_count) is int and excluded_count == count and
            isinstance(evidence.get("decisions"), list) and len(evidence["decisions"]) == count and
            (not previous_boundary or previous_boundary_valid(with_rows=False)))
    if previous_boundary:
        return False
    if terminal.get("status") == "safety_aborted":
        return False
    if job.reward_contract_version == TIMED_CONTRACT_VERSION and (
            evidence.get("learning_eligible") is not True or evidence.get("complete_match") is not True or
            evidence.get("learning_mode") != "complete_match"):
        return False
    return bool(result.rows) and evidence.get("decision_count") == len(result.rows)


def _rebuild_after_discard(env, result, config, counters, stop):
    """Never repair an invalid native state in place or rerun the discarded job."""
    _validated_isolation_discard(result.evidence, config)
    if result.rows:
        raise InvalidRound("A discarded round cannot retain PPO rows")
    guard = getattr(env, "round_isolation_policy", None)
    from .round_isolation import validate_isolation_info
    validate_isolation_info(result.evidence["termination"], guard)
    before = result.evidence.get("physical_accounting", {})
    if before.get("exact") is not True or not isinstance(before.get("measured_physical_seconds"), (int,float)):
        raise InvalidRound("Discarded round needs exact cost before rebuilding")
    original_seconds = before["measured_physical_seconds"]
    old = env
    started = time.monotonic()
    fresh = None
    try:
        old.close()
        stop.check()
        fresh = _resolve(config.env_factory)(config.scene, **config.env_kwargs)
        if fresh is old:
            raise InvalidRound("Isolation requires a new environment object")
        if _env_identity(fresh) != config.expected_env_identity or _source_identity() != config.expected_source_identity:
            raise InvalidRound("Rebuilt environment/source identity differs")
        obs = fresh.reset()
        stop.check()
        fresh_guard = getattr(fresh, "round_isolation_policy", None)
        if fresh_guard is None or fresh_guard.identity() != _isolation_policy_identity(config):
            raise InvalidRound("Rebuilt physical isolation policy differs")
        fresh_guard.validate_source()
        data = fresh.physics.scene.data
        from .sword_arm_safety_cutoff import _STATE_SHAPES
        for name in (*_STATE_SHAPES, "xfrc_applied"):
            if not np.isfinite(np.asarray(getattr(data, name))).all():
                raise InvalidRound("Rebuilt native state is nonfinite: " + name)
        if not isinstance(obs, dict) or set(obs) != set(SLOTS):
            raise InvalidRound("Rebuild must return both physical observations")
        for slot in SLOTS:
            value = obs[slot].get("public") if isinstance(obs[slot],dict) else obs[slot]
            vector = np.asarray(value)
            if vector.shape != (89,) or not np.isfinite(vector).all():
                raise InvalidRound("Rebuild reset observations are not finite shared89")
        encoder = _build_encoder(fresh, obs)
        if encoder.metadata() != config.policy_metadata["encoder"]:
            raise InvalidRound("Rebuilt encoder differs")
        if _env_identity(fresh) != config.expected_env_identity or _source_identity() != config.expected_source_identity:
            raise InvalidRound("Rebuilt post-reset identity differs")
        measured = _native_clock(fresh)
        if measured is None or not 0 <= measured <= 2.:
            raise InvalidRound("Rebuild initialization needs exact bounded native cost")
        counters = dict(consecutive=counters["consecutive"]+1,total=counters["total"]+1)
        result.evidence["environment_rebuild"] = dict(version=REBUILD_VERSION,success=True,
            old_environment_closed=True,fresh_object_verified=True,finite_reset_observations=True,
            finite_native_state=True,
            environment_identity_sha256=_digest(config.expected_env_identity),
            source_identity_sha256=_digest(config.expected_source_identity),encoder_metadata=encoder.metadata(),
            initialization_physical_seconds=measured,elapsed_wall_seconds=time.monotonic()-started)
        result.evidence["isolation_worker_state"] = counters
        result.evidence["isolation_experiment_limit_reached"] = counters["consecutive"] >= 3
        result.evidence["physical_accounting"] = dict(before,
            round_measured_physical_seconds=original_seconds,
            rebuild_initialization_physical_seconds=measured,
            measured_physical_seconds=original_seconds+measured,
            measurement_source="discarded_round_plus_verified_new_environment_initialization")
        result.runtime_rng_state = _capture_runtime_rng()
        return fresh, counters
    except BaseException as exc:
        result.evidence["environment_rebuild"] = dict(version=REBUILD_VERSION,success=False,
            old_environment_closed=True,elapsed_wall_seconds=time.monotonic()-started)
        result.evidence["physical_accounting"] = dict(before,exact=False,
            measurement_source="rebuild_failed_requires_conservative_attempt_reservation")
        if fresh is not None:
            try:
                fresh.close()
            except BaseException as cleanup_error:
                add_secondary(exc,cleanup_error,stage="failed_rebuild_cleanup")
        raise


def _build_opponent(job, env, policy_metadata):
    spec, kind = job.opponent, job.opponent.get("kind")
    if kind == "selfplay":
        opponent = _policy(policy_metadata)
        opponent.load_state_dict(spec["state_dict"])
        identity = weights_sha(opponent)
    elif kind == "passive":
        from .a1_opponents import PassiveOpponent
        opponent = PassiveOpponent()
        identity = _digest(opponent.identity())
    elif kind == "reference_attack":
        from .a1_opponents import ReferenceOpponent
        opponent = ReferenceOpponent(spec["reference"], env.node_names, env.action_names,
                                     catalog=env.catalog,
                                     start_delay_s=spec.get("start_delay_s", 0.))
        identity = _digest(opponent.identity())
    elif kind == "factory":
        # Explicit extension for a versioned curriculum opponent. This receives
        # the environment for catalog binding, never a learner observation.
        opponent = _resolve(spec["factory"])(env=env, **spec.get("kwargs", {}))
        identity = _digest(opponent.identity())
    else:
        raise ValueError("Unknown explicit opponent kind")
    if identity != spec.get("identity_sha256"):
        raise InvalidRound("Frozen opponent identity does not match centrally assigned job")
    return opponent, identity


def _opponent_identity(opponent, kind):
    return weights_sha(opponent) if kind == "selfplay" else _digest(opponent.identity())


def _native_clock(env):
    try:
        value = float(env.scene.data.time)
        return value if math.isfinite(value) and value >= 0. else None
    except (AttributeError, TypeError, ValueError):
        return None


def _account_attempt(env, evidence, started, before_clock, prior_preparation):
    after = _native_clock(env)
    preparation = getattr(env, "last_preparation", None)
    if not started:
        measured, source = 0., "no_collection_started"
    elif after is not None and (evidence.get("status") in ("running", "complete")
            or (preparation is not prior_preparation and isinstance(preparation, dict)
                and preparation.get("native_start_tick") == 0
                and preparation.get("native_start_time_s") == 0.)):
        measured, source = after, "native_clock_after_current_reset"
    elif evidence.get("status") == "complete":
        measured = float(evidence["duration_s"]) + float(evidence.get("setup_sim_seconds", 0.))
        measured += float(evidence.get("termination", {}).get("preparation_charged_physical_seconds", 0.))
        source = "complete_round_and_preparation_evidence"
    else:
        measured, source = None, "unknown_aborted_attempt_requires_budget_reservation"
    return dict(measured_physical_seconds=measured, measurement_source=source,
                exact=measured is not None, final_native_clock_s=after)


def execute_round(job, config, env, *, learner=None, stop_request=None,
                  worker_index=-1):
    """Run one centrally prepared job; also usable for serial/parallel parity.

    ``env`` is owned by this worker. No source, model or shared policy mutation
    is allowed here; evidence files must be unique for every assigned round.
    """
    _validate_job(job)
    wall_start, cpu_start = time.monotonic(), time.process_time()
    evidence = copy.deepcopy(job.evidence_base)
    evidence.update(round_index=job.round_index, update_index=job.update_index,
                    learner_slot=job.learner_slot,
                    learner_weights_sha256=job.learner_weights_sha256,
                    parallel_collection=dict(version=PARALLEL_VERSION,
                        rng_version=RNG_VERSION, round_seed=job.rng_seed,
                        worker_index=worker_index, worker_pid=os.getpid()))
    collection_started = False
    before_clock = _native_clock(env)
    prior_preparation = getattr(env, "last_preparation", None)
    def persist(value):
        if job.evidence_path is not None:
            _json_atomic(Path(job.evidence_path), value)

    try:
        if _env_identity(env) != config.expected_env_identity:
            raise InvalidRound("Worker environment identity changed before round")
        if config.expected_source_identity is not None \
                and _source_identity() != config.expected_source_identity:
            raise InvalidRound("Worker source identity changed before round")
        _restore_runtime_rng(job)
        learner = _policy(config.policy_metadata) if learner is None else learner
        if learner.metadata() != config.policy_metadata:
            raise InvalidRound("Worker learner policy metadata mismatch")
        learner.load_state_dict(job.learner_state)
        learner.eval()
        for parameter in learner.parameters():
            parameter.requires_grad_(False)
        if weights_sha(learner) != job.learner_weights_sha256:
            raise InvalidRound("Assigned learner weights digest mismatch")
        opponent, opponent_id = _build_opponent(job, env, config.policy_metadata)
        generators = {}
        for name, state in job.generator_states.items():
            generators[name] = torch.Generator().set_state(state)
        evidence.update(opponent_id=opponent_id, opponent_type=job.opponent["kind"])
        setup_args = {}
        if job.setup_spec is not None:
            hook = _resolve(job.setup_spec["factory"])(**job.setup_spec["kwargs"])
            if not callable(hook):
                raise ValueError("Round setup factory must return a callable")
            setup_args["round_setup"] = hook
        collection_started = True
        rows = collect_round(env, learner, opponent, job.learner_slot, generators,
                             deadline=job.deadline, evidence=evidence,
                             stop_request=stop_request, persist_evidence=persist,
                             reset_kwargs=job.reset_kwargs,
                             strict_reward_contract=job.strict_reward_contract,
                             reward_contract_version=job.reward_contract_version,
                             bootstrap_safety_truncation=job.bootstrap_safety_truncation,
                             **setup_args)
        if weights_sha(learner) != job.learner_weights_sha256 \
                or _opponent_identity(opponent, job.opponent["kind"]) != opponent_id:
            raise InvalidRound("Learner or frozen opponent mutated during round")
        if _env_identity(env) != config.expected_env_identity:
            raise InvalidRound("Worker environment identity changed during round")
        if config.expected_source_identity is not None \
                and _source_identity() != config.expected_source_identity:
            raise InvalidRound("Worker source identity changed during round")
        evidence["parallel_collection"].update(
            wall_seconds=time.monotonic() - wall_start,
            cpu_seconds=time.process_time() - cpu_start,
            peak_rss_kib=_peak_rss_kib(),
            environment_identity_sha256=_digest(config.expected_env_identity),
            source_identity_sha256=(None if config.expected_source_identity is None
                                    else _digest(config.expected_source_identity)))
        evidence["transitions"] = rows
        evidence["physical_accounting"] = _account_attempt(
            env, evidence, collection_started, before_clock, prior_preparation)
        persist(evidence)
        return RoundResult(job.round_index, job.update_index, rows, evidence,
                           {name: generator.get_state().clone()
                            for name, generator in generators.items()},
                           _capture_runtime_rng(), worker_index, os.getpid())
    except BaseException as exc:
        evidence["physical_accounting"] = _account_attempt(
            env, evidence, collection_started, before_clock, prior_preparation)
        # A failed preparation is not free interaction. Preserve its native
        # accounting even when no learner decision could be collected.
        preparation = getattr(env, "last_preparation", None)
        if isinstance(preparation, dict):
            evidence["common_preparation"] = copy.deepcopy(preparation)
            if "charged_physical_seconds" not in evidence:
                evidence["charged_physical_seconds"] = preparation.get("charged_physical_seconds")
        details = describe_failure(exc)
        attach_failure(exc, details)
        evidence.update(status=("interrupted_pending_batch_discarded" if operational_report(details)
                               else "unconfirmed_pending_batch_discarded" if unconfirmed_report(details)
                               else "invalid_pending_batch_discarded"),
                        error=f"{type(exc).__name__}: {details['error']}",
                        failure_details=details)
        try:
            persist(evidence)
        except BaseException as save_error:
            # This is secondary evidence loss, never a replacement for the
            # original physics/source/contract failure.
            add_secondary(exc, save_error, stage="round_failure_evidence_write")
        raise


class _WorkerStop:
    def __init__(self, event, parent_pid=None):
        self.event = event
        self.parent_pid = parent_pid

    def check(self):
        if self.event.is_set() or (self.parent_pid is not None and os.getppid() != self.parent_pid):
            raise TrainingInterrupted("parallel_batch_cancelled")


def _send(connection, value):
    # Plain bytes avoid Torch shared-storage lifetime dependencies after a
    # worker exits. These transports carry local trusted jobs, never downloads.
    connection.send_bytes(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))


def _receive(connection):
    return pickle.loads(connection.recv_bytes())


def _error_message(exc, *, worker_index, round_index=None):
    details = describe_failure(exc)
    result = dict(kind="error", exception_type=type(exc).__name__, error=details["error"],
                  traceback=details["traceback"], failure_details=details,
                  worker_index=worker_index, worker_pid=os.getpid())
    if round_index is not None:
        result["round_index"] = round_index
    return result


def _raise_worker_failure(message, description):
    if operational_report(message.get("failure_details")):
        raise OperationalRolloutFailure(description, failure=message)
    if unconfirmed_report(message.get("failure_details")):
        raise UnconfirmedWorkerInterruption(description, failure=message)
    raise ParallelRolloutFailure(description, failure=message)


def _close_preserving(pool, primary):
    try:
        pool.close(cancel=True)
    except BaseException as cleanup_error:
        add_secondary(primary, cleanup_error, stage="worker_pool_cleanup")


def _worker_main(connection, config, cancel_event, worker_index, parent_pid):
    env = None
    try:
        stop = _WorkerStop(cancel_event, parent_pid)
        stop.check()
        torch.set_num_threads(config.cpu_threads)
        env = _resolve(config.env_factory)(config.scene, **config.env_kwargs)
        stop.check()
        if _env_identity(env) != config.expected_env_identity:
            raise InvalidRound("Spawned worker environment identity mismatch")
        if config.expected_source_identity is not None \
                and _source_identity() != config.expected_source_identity:
            raise InvalidRound("Spawned worker source identity mismatch")
        obs = env.reset()
        stop.check()
        if _build_encoder(env, obs).metadata() != config.policy_metadata["encoder"]:
            raise InvalidRound("Spawned environment encoder mismatch")
        learner = _policy(config.policy_metadata)
        isolation = _isolation_policy_identity(config) is not None
        counters = copy.deepcopy(config.isolation_rebuild_counters.get(str(worker_index),
                                      dict(consecutive=0, total=0)))
        if isolation and (set(counters) != {"consecutive", "total"} or
                any(type(v) is not int or v < 0 for v in counters.values()) or
                counters["total"] < counters["consecutive"] or counters["consecutive"] > 3):
            raise InvalidRound("Invalid restored isolation worker counters")
        _send(connection, dict(kind="ready", worker_index=worker_index, pid=os.getpid(),
                               environment_identity=_env_identity(env),
                               peak_rss_kib=_peak_rss_kib(),
                               initialization_physical_seconds=_native_clock(env)))
        while True:
            message = _receive(connection)
            if message is None:
                break
            try:
                if isolation and counters["consecutive"] >= 3:
                    raise InvalidRound("Isolation experiment limit reached; no fourth round may be dispatched")
                result = execute_round(message, config, env, learner=learner,
                                       stop_request=stop,
                                       worker_index=worker_index)
                if isolation:
                    try:
                        if result.evidence.get("learning_mode") == "isolated_round_discard":
                            env, counters = _rebuild_after_discard(env, result, config, counters, stop)
                        else:
                            counters = dict(consecutive=0, total=counters["total"])
                            result.evidence["isolation_worker_state"] = copy.deepcopy(counters)
                        if message.evidence_path is not None:
                            _json_atomic(message.evidence_path, result.evidence)
                    except BaseException as exc:
                        try:
                            if message.evidence_path is not None:
                                _json_atomic(message.evidence_path, result.evidence)
                        except BaseException as write_error:
                            add_secondary(exc, write_error, stage="isolation_rebuild_evidence_write")
                        raise
                _send(connection, dict(kind="result", result=result))
            except BaseException as exc:
                _send(connection, _error_message(exc, worker_index=worker_index,
                                                 round_index=message.round_index))
                break
    except BaseException as exc:
        try:
            _send(connection, _error_message(exc, worker_index=worker_index))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        for operation in ((lambda: env.close()) if env is not None and callable(getattr(env, "close", None)) else None,
                          connection.close):
            if operation is not None:
                try:
                    operation()
                except BaseException as cleanup_error:
                    print("Worker cleanup diagnostic: " + repr(bounded(describe_failure(cleanup_error))),
                          file=sys.stderr, flush=True)


class ParallelRolloutPool:
    """Persistent CPU-only spawn pool, with explicit resource ceiling.

    ``max_workers`` is deliberately required: the caller must derive an admitted
    ceiling from its CPU/memory allocation and measured per-worker memory. This
    library neither requests resources nor silently selects all available CPUs.
    """
    def __init__(self, config, *, workers, max_workers, startup_timeout=180., stop_request=None):
        if not isinstance(config, RolloutWorkerConfig) \
                or type(config.cpu_threads) is not int or config.cpu_threads != 1:
            raise ValueError("Explicit worker configuration with one CPU thread required")
        if type(workers) is not int or type(max_workers) is not int \
                or not 1 <= workers <= max_workers:
            raise ValueError("Worker count must fit the explicit admitted resource ceiling")
        if isinstance(startup_timeout, bool) or not isinstance(startup_timeout, (float, int)) \
                or not math.isfinite(startup_timeout) or not 0 < startup_timeout <= 1800:
            raise ValueError("Bounded positive startup timeout required")
        if not config.expected_env_identity or not isinstance(config.env_kwargs, dict):
            raise ValueError("Explicit environment identity and constructor arguments required")
        _resolve(config.env_factory)
        _policy(config.policy_metadata)
        self.config, self.workers = copy.deepcopy(config), workers
        self._closed, self._collecting = False, False
        self._ctx = mp.get_context("spawn")
        self._cancel = self._ctx.Event()
        self._processes, self._connections, self.worker_metadata = [], [], []
        try:
            for index in range(workers):
                if stop_request is not None:
                    stop_request.check()
                parent, child = self._ctx.Pipe(duplex=True)
                process = self._ctx.Process(target=_worker_main,
                    args=(child, self.config, self._cancel, index, os.getpid()),
                    name=f"a1-rollout-{index}", daemon=False)
                process.start()
                child.close()
                self._connections.append(parent)
                self._processes.append(process)
            pending = set(range(workers))
            deadline = time.monotonic() + startup_timeout
            while pending:
                if stop_request is not None:
                    stop_request.check()
                if time.monotonic() >= deadline:
                    raise TrainingInterrupted("parallel_worker_startup_timeout")
                for index in list(pending):
                    if self._connections[index].poll(.02):
                        try:
                            message = _receive(self._connections[index])
                        except (EOFError, OSError) as exc:
                            raise UnconfirmedWorkerInterruption(
                                f"Worker {index} startup transport failed: {exc}") from exc
                        if message.get("kind") != "ready":
                            if message.get("worker_index") != index \
                                    or message.get("worker_pid") != self._processes[index].pid:
                                raise ParallelRolloutFailure("Worker startup error identity mismatch", failure=message)
                            _raise_worker_failure(message, "Worker startup failed")
                        self.worker_metadata.append(message)
                        pending.remove(index)
                    elif self._processes[index].exitcode is not None:
                        raise UnconfirmedWorkerInterruption(f"Worker {index} exited during startup")
            self.worker_metadata.sort(key=lambda row: row["worker_index"])
        except BaseException as exc:
            known_ready = {row["worker_index"] for row in self.worker_metadata}
            try:
                self._settle_operational_failure(exc,
                    {index: None for index in range(len(self._processes)) if index not in known_ready},
                    startup=True)
            except BaseException as diagnostic_error:
                add_secondary(exc, diagnostic_error, stage="sibling_startup_evidence")
            _close_preserving(self, exc)
            raise

    def _settle_operational_failure(self, primary, active, *, startup=False):
        """Cancel cooperatively and retain peers' evidence before any teardown.

        Only proven OS/control failures are candidates. A hard sibling report,
        wrong protocol identity, unacknowledged death or missing cancellation
        acknowledgement makes that whole candidate non-resumable for review.
        This never collects replacement rounds or accepts their PPO rows.
        """
        if not operational_report(describe_failure(primary)):
            return
        active = dict(active)
        reported = getattr(primary, "failure", None) or {}
        primary_index = reported.get("worker_index")
        active.pop(primary_index, None)
        observations = []
        def problem(reason, record, *, unconfirmed=False):
            error = (UnconfirmedWorkerInterruption(reason) if unconfirmed else ParallelRolloutFailure(reason))
            error.record = bounded(record)
            add_secondary(primary, error, stage="sibling_worker_evidence")
            observations.append(dict(status="unconfirmed_worker_state" if unconfirmed else "hard_invalidity",
                                     reason=reason, record=bounded(record)))
        for index, process in enumerate(self._processes):
            if index != primary_index and index not in active and process.exitcode is not None:
                problem("Idle worker exited without an acknowledged report", dict(
                    worker_index=index, exitcode=process.exitcode), unconfirmed=True)
        self._cancel.set()
        deadline = time.monotonic() + 2.
        while active and time.monotonic() < deadline:
            for index in list(active):
                job = active[index]
                process, connection = self._processes[index], self._connections[index]
                try:
                    if connection.poll(.02):
                        message = _receive(connection)
                        if message.get("kind") == "result" and isinstance(message.get("result"), RoundResult):
                            reported_index, expected_pid = message["result"].worker_index, message["result"].worker_pid
                        else:
                            reported_index = message.get("worker_index")
                            expected_pid = message.get("pid") if message.get("kind") == "ready" else message.get("worker_pid")
                        if reported_index != index or expected_pid != process.pid:
                            problem("Sibling worker report identity mismatch", message)
                        elif message.get("kind") == "error":
                            if not startup and message.get("round_index") != job.round_index:
                                problem("Sibling worker round identity mismatch", message)
                            elif operational_report(message.get("failure_details")):
                                secondary = OperationalRolloutFailure("Sibling worker stopped", failure=message)
                                add_secondary(primary, secondary, stage="sibling_worker_evidence")
                                observations.append(dict(status="acknowledged_interruption", message=bounded(message)))
                            elif unconfirmed_report(message.get("failure_details")):
                                secondary = UnconfirmedWorkerInterruption("Sibling worker state is unconfirmed", failure=message)
                                add_secondary(primary, secondary, stage="sibling_worker_evidence")
                                observations.append(dict(status="unconfirmed_worker_state", message=bounded(message)))
                            else:
                                problem("Sibling worker reported hard or unknown failure", message)
                        elif startup and message.get("kind") == "ready" \
                                and message.get("environment_identity") == self.config.expected_env_identity:
                            observations.append(dict(status="acknowledged_ready", worker_index=index))
                        elif not startup and message.get("kind") == "result":
                            result = message.get("result")
                            if not isinstance(result, RoundResult) or result.worker_index != index \
                                    or result.worker_pid != process.pid or result.round_index != job.round_index \
                                    or result.update_index != job.update_index \
                                    or result.evidence.get("status") != "complete" \
                                    or result.evidence.get("learner_weights_sha256") != job.learner_weights_sha256 \
                                    or result.evidence.get("opponent_id") != job.opponent["identity_sha256"]:
                                problem("Sibling completion identity/completeness mismatch", dict(worker_index=index))
                            else:
                                observations.append(dict(status="acknowledged_complete_discarded", worker_index=index,
                                                         round_index=result.round_index))
                        else:
                            problem("Unexpected sibling worker message", message)
                        del active[index]
                    elif process.exitcode is not None:
                        problem("Sibling worker exited without an acknowledged report", dict(
                            worker_index=index, exitcode=process.exitcode), unconfirmed=True)
                        del active[index]
                except BaseException as diagnostic_error:
                    problem("Sibling worker state could not be verified", dict(worker_index=index,
                         failure_details=describe_failure(diagnostic_error)),
                         unconfirmed=isinstance(diagnostic_error, (EOFError, OSError)))
                    del active[index]
        for index in active:
            problem("Sibling worker did not acknowledge bounded cancellation", dict(worker_index=index), unconfirmed=True)
        details = describe_failure(primary)
        details["sibling_worker_evidence"] = bounded(observations)
        attach_failure(primary, details)
        if isinstance(getattr(primary, "failure", None), dict):
            primary.failure["sibling_worker_evidence"] = bounded(observations)

    def collect(self, jobs, *, stop_request=None):
        if self._closed or self._collecting:
            raise RuntimeError("Pool is closed or already collecting")
        jobs = list(jobs)
        if not jobs:
            raise ValueError("A nonempty complete-round batch is required")
        for job in jobs:
            _validate_job(job)
        if len({job.round_index for job in jobs}) != len(jobs):
            raise ValueError("Duplicate round IDs are forbidden")
        if len({job.update_index for job in jobs}) != 1 \
                or len({job.learner_weights_sha256 for job in jobs}) != 1:
            raise ValueError("One update and one frozen learner version per batch required")
        paths = [str(Path(job.evidence_path).resolve()) for job in jobs if job.evidence_path is not None]
        if len(paths) != len(set(paths)) or any(Path(path).exists() for path in paths):
            raise ValueError("Evidence paths must be unique and must not overwrite existing records")
        for job in jobs:
            # Snapshot now: later parent mutation cannot alter queued weights or
            # generator states while earlier rounds run.
            pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL)
        jobs = copy.deepcopy(jobs)
        deadline = min(job.deadline for job in jobs)
        active, results, next_job = {}, {}, 0
        self._collecting = True
        try:
            while len(results) < len(jobs):
                if stop_request is not None:
                    stop_request.check()
                if time.monotonic() >= deadline:
                    raise TrainingInterrupted("parallel_batch_wall_clock_budget")
                for index in range(self.workers):
                    if index not in active and next_job < len(jobs):
                        try:
                            _send(self._connections[index], jobs[next_job])
                        except (BrokenPipeError, EOFError, OSError) as exc:
                            raise UnconfirmedWorkerInterruption(
                                f"Worker {index} dispatch failed: {exc}") from exc
                        active[index] = next_job
                        next_job += 1
                ready = wait([self._connections[index] for index in active], timeout=.05)
                for connection in ready:
                    index = self._connections.index(connection)
                    position = active.pop(index)
                    try:
                        message = _receive(connection)
                    except (EOFError, OSError) as exc:
                        raise UnconfirmedWorkerInterruption(
                            f"Worker {index} result transport failed: {exc}") from exc
                    if message.get("kind") != "result":
                        if message.get("worker_index") != index \
                                or message.get("worker_pid") != self._processes[index].pid \
                                or message.get("round_index") != jobs[position].round_index:
                            raise ParallelRolloutFailure("Worker error identity mismatch", failure=message)
                        _raise_worker_failure(message,
                            f"Round {jobs[position].round_index} failed; pending batch discarded")
                    result = message["result"]
                    if not isinstance(result, RoundResult) \
                            or result.round_index != jobs[position].round_index \
                            or result.update_index != jobs[position].update_index \
                            or result.evidence.get("learner_weights_sha256") != jobs[position].learner_weights_sha256 \
                            or result.evidence.get("round_index") != jobs[position].round_index \
                            or result.evidence.get("update_index") != jobs[position].update_index \
                            or result.evidence.get("learner_slot") != jobs[position].learner_slot \
                            or result.evidence.get("opponent_id") != jobs[position].opponent["identity_sha256"] \
                            or result.evidence.get("status") != "complete" \
                            or not _valid_learning_rows(result, jobs[position], self.config) \
                            or set(result.generator_states) != set(jobs[position].generator_states) \
                            or result.worker_index != index \
                            or result.worker_pid != self._processes[index].pid \
                            or result.evidence.get("parallel_collection", {}).get(
                                "environment_identity_sha256") != _digest(self.config.expected_env_identity):
                        raise ParallelRolloutFailure("Worker result identity/completeness mismatch")
                    results[position] = result
                # A verified complete result is authoritative even if its
                # process exits immediately afterwards. No unconfirmed rows
                # enter learning; a later dispatch to a dead worker still
                # quarantines that later, incomplete batch.
                if len(results) == len(jobs):
                    for index, process in enumerate(self._processes):
                        if process.exitcode not in (None, 0):
                            raise UnconfirmedWorkerInterruption(
                                f"Worker {index} failed after its result: {process.exitcode}")
                    break
                for index, process in enumerate(self._processes):
                    if process.exitcode is not None:
                        raise UnconfirmedWorkerInterruption(f"Worker {index} exited unexpectedly: {process.exitcode}")
            return [results[position] for position in range(len(jobs))]
        except BaseException as exc:
            try:
                self._settle_operational_failure(exc,
                    {index: jobs[position] for index, position in active.items()})
            except BaseException as diagnostic_error:
                add_secondary(exc, diagnostic_error, stage="sibling_round_evidence")
            _close_preserving(self, exc)
            raise
        finally:
            self._collecting = False

    def close(self, *, cancel=False):
        if self._closed:
            return
        self._closed = True
        if cancel:
            self._cancel.set()
        for connection in self._connections:
            try:
                _send(connection, None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        deadline = time.monotonic() + 2.
        for process in self._processes:
            process.join(max(0., deadline - time.monotonic()))
        for process in self._processes:
            if process.is_alive():
                process.terminate()
        for process in self._processes:
            process.join(1.)
            if process.is_alive():
                process.kill()
                process.join(1.)
        for connection in self._connections:
            connection.close()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Closed pool cannot be reopened")
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None:
            _close_preserving(self, exc)
        else:
            self.close()
