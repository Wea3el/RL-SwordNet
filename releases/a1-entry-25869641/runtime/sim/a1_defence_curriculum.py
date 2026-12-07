"""Explicit native preparation for left/right defence-practice episodes.

Only a training-distribution helper: it neither changes the common referee nor
chooses the learner's defence.  It executes the existing, reviewed preparation
edge from the ordinary initial guard while the reference opponent uses its own
normal controller.  The learner then receives the unmodified current public
observation and the complete legal mask.  No qpos/time resets, fabricated ready
flags, action-family restrictions, or successful-parry rewards are provided.

The old paired examples establish exact opportunities, not timing tolerance or
policy quality.  A new prelude/distribution must still be checked natively.
Upper defence is deliberately excluded here: it has not been established as a
counterattack-isolated practice case.
"""
from __future__ import annotations

import copy
import hashlib
import math
from numbers import Real
import time

from .a1_reward_contract import CONTRACT_VERSION, validate_reward_step


VERSION = "a1_native_defence_prelude_candidate_v1"
SLOTS = ("a1", "a2")
SPECIFICATIONS = {
    "left": dict(preparation_id=15, end_node="parry_left_ready",
                 minimum_handoff_time_s=3.4, reference_ids=(25, 1, 26)),
    "right": dict(preparation_id=17, end_node="parry_right_ready",
                  minimum_handoff_time_s=2.2, reference_ids=(21, 3, 24)),
}


class DefencePreludeError(ValueError):
    """The declared preparation did not produce a usable learning start."""


class DefencePreludeInterrupted(TimeoutError):
    """An operational bound was reached; never fabricate a completed episode."""


def _time(observations):
    try:
        values = [observations[s]["time_s"] for s in SLOTS]
    except (KeyError, TypeError) as exc:
        raise DefencePreludeError("Both physical slots need current observations") from exc
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in values):
        raise DefencePreludeError("Finite physical observation clocks required")
    if abs(values[0] - values[1]) > 1e-9:
        raise DefencePreludeError("Physical slot clocks disagree")
    return float(values[0])


def _native_state(env):
    """Control-boundary evidence, not a claim to log every native substep."""
    data = env.scene.data
    record = {name: getattr(data, name).tolist() for name in ("qpos", "qvel")}
    record["qpos_sha256"] = hashlib.sha256(data.qpos.tobytes()).hexdigest()
    return record


def prepare_defence_episode(env, observations, opponent, learner_slot, region, *,
                            deadline, persist_evidence=None, stop_request=None,
                            clock=time.monotonic, max_prelude_s=5.):
    """Advance an existing ordinary reset; return ``(observations, evidence)``.

    The caller must have reset the common environment once and created a fresh
    ReferenceOpponent.  That SAME opponent instance continues after handoff.
    The initial prefix contributes no PPO actions.  It must be recorded, have
    zero reward and no terminal event; otherwise this candidate is unusable,
    not a learner failure.  The original 60-second clock is never restarted.

    Operational interruptions raise DefencePreludeInterrupted.  Preparation,
    reward or evidence failures raise DefencePreludeError.  Both must abort
    the pending collection rather than becoming draw samples or hidden retries.
    """
    if learner_slot not in SLOTS or region not in SPECIFICATIONS:
        raise DefencePreludeError("Only explicit left/right defence practice is supported")
    if not isinstance(max_prelude_s, Real) or isinstance(max_prelude_s, bool) or \
            not math.isfinite(max_prelude_s) or max_prelude_s <= 0:
        raise DefencePreludeError("A finite positive prelude bound is required")
    if not isinstance(deadline, Real) or isinstance(deadline, bool) or not math.isfinite(deadline):
        raise DefencePreludeError("A finite absolute wall deadline is required")
    spec = SPECIFICATIONS[region]
    identity_getter = getattr(env, "identity", None)
    reward_version = (identity_getter().get("reward_contract", CONTRACT_VERSION)
                      if callable(identity_getter) else CONTRACT_VERSION)
    other_slot = SLOTS[1 - SLOTS.index(learner_slot)]
    initial_time = _time(observations)
    if initial_time < 0 or initial_time > .100000001:
        raise DefencePreludeError("Prelude requires the ordinary initial reset/warmup, not a mid-round restart")
    identity = opponent.identity()
    reference = identity.get("reference", {})
    if identity.get("opponent_type") != "reference_attack" or reference.get("name") != region or \
            tuple(edge.get("action_id") for edge in reference.get("chain", [])) != spec["reference_ids"]:
        raise DefencePreludeError("The matching unmodified reference opponent is required")
    diagnostics = opponent.diagnostics()
    if diagnostics.get("requests") or diagnostics.get("pending_index") != 0 or diagnostics.get("active"):
        raise DefencePreludeError("A fresh reference opponent is required for every prelude")
    prep = spec["preparation_id"]
    try:
        prep_row = env.catalog["actions"][env.action_names[prep]]
        end_index = env.node_names.index(spec["end_node"])
        start_index = env.node_names.index("upright_side_ready")
    except (KeyError, IndexError, ValueError) as exc:
        raise DefencePreludeError("Required current-Lite preparation is missing") from exc
    if prep_row["start_guard"] != "upright_side_ready" or prep_row["end_guard"] != spec["end_node"]:
        raise DefencePreludeError("Preparation topology differs from the reviewed candidate")
    if any(observations[s]["node_idx"] != start_index or observations[s]["action_idx"] != 0 for s in SLOTS):
        raise DefencePreludeError("Both slots must start at the ordinary initial guard")
    dt = float(env.decision_dt)
    if not math.isfinite(dt) or dt <= 0:
        raise DefencePreludeError("A finite positive control period is required")

    evidence = dict(version=VERSION, status="preparing", candidate_only=True,
                    capability_admission=False, learner_slot=learner_slot,
                    region=region, preparation_action_id=prep,
                    initial_time_s=initial_time, minimum_handoff_time_s=spec["minimum_handoff_time_s"],
                    initial_native_state=_native_state(env), steps=[],
                    observation_modified=False, action_mask_modified=False,
                    qpos_or_time_reset=False, ppo_prefix_actions=False,
                    clock_policy="consume the original episode clock; do not restart at handoff",
                    evidence_resolution="native state at each existing control boundary, not every physics substep")
    requested = False

    def persist():
        if persist_evidence is not None:
            persist_evidence(copy.deepcopy(evidence))

    persist()
    try:
        for _ in range(math.ceil(max_prelude_s / dt) + 1):
            if stop_request is not None:
                stop_request.check()
            if clock() >= deadline:
                raise DefencePreludeInterrupted("wall_clock_budget_during_defence_prelude")
            now = _time(observations)
            own = observations[learner_slot]
            if requested and own["ready"] and own["action_idx"] == 0 and own["node_idx"] == end_index \
                    and now + 1e-9 >= spec["minimum_handoff_time_s"]:
                evidence.update(status="prepared_candidate", handoff_time_s=now,
                                consumed_sim_time_s=now-initial_time,
                                final_native_state=_native_state(env),
                                opponent_diagnostics=opponent.diagnostics(),
                                remaining_episode_s=float(env.physics.cfg.episode_s)-now)
                persist()
                return observations, evidence
            if now - initial_time >= max_prelude_s - 1e-9:
                raise DefencePreludeError("Preparation exceeded its declared simulation-time bound")
            own_action = 0
            if not requested and own["ready"] and own["action_idx"] == 0:
                if not own["mask"][prep]:
                    raise DefencePreludeError("Actual initial mask rejects the preparation")
                own_action = prep
                requested = True
                evidence["preparation_requested_s"] = now
            other = opponent.act(observations[other_slot])
            actions = {learner_slot: own_action, other_slot: other.action}
            nxt, rewards, done, info = env.step(actions)
            record = dict(before_s=now, actions=dict(actions), rewards=copy.deepcopy(rewards),
                          done=done, info=copy.deepcopy(info), native_state=_native_state(env))
            evidence["steps"].append(record)
            # Validate before excluding any prefix samples from PPO.  A scored
            # or fouled prefix must never be silently discarded as warmup.
            try:
                # Preparation cannot hide a terminal/rewarded prefix. It must
                # nevertheless validate against the environment actually used.
                validate_reward_step(rewards, done, info,
                    contract_version=reward_version)
            except ValueError as exc:
                raise DefencePreludeError("Invalid prelude settlement: " + str(exc)) from exc
            if done or any(rewards[s] != 0. for s in SLOTS):
                raise DefencePreludeError("A terminal or rewarded prefix cannot become a learner start")
            after = _time(nxt)
            if abs(after - now - dt) > 1e-8:
                raise DefencePreludeError("Prelude clock is not one contiguous control step")
            record["after_s"] = after
            observations = nxt
            if len(evidence["steps"]) % 25 == 0:
                persist()
        raise DefencePreludeError("Prelude exhausted its bounded step count")
    except Exception as exc:
        evidence.update(status="interrupted" if isinstance(exc, DefencePreludeInterrupted) else "rejected",
                        error=f"{type(exc).__name__}: {exc}", opponent_diagnostics=opponent.diagnostics())
        persist()
        raise


def make_defence_setup(region, max_prelude_s=5.):
    """Build the collector's explicit, versioned defence-prelude hook.

    The import of TrainingInterrupted is delayed to avoid a module cycle.  A
    prelude wall timeout is an operational interruption, not invalid physics.
    Partial and final prefix evidence stay inside the complete round record.
    """
    if region not in SPECIFICATIONS:
        raise DefencePreludeError("Only left/right defence setup is supported")
    if not isinstance(max_prelude_s, Real) or isinstance(max_prelude_s, bool) or \
            not math.isfinite(max_prelude_s) or max_prelude_s <= 0:
        raise DefencePreludeError("A finite positive prelude bound is required")

    def setup(*, env, obs, opponent, learner_slot, evidence, deadline,
              stop_request, persist_evidence):
        def save(prelude):
            evidence["defence_prelude"] = prelude
            if persist_evidence is not None:
                persist_evidence(evidence)

        try:
            obs, prelude = prepare_defence_episode(env, obs, opponent, learner_slot, region,
                deadline=deadline, stop_request=stop_request, persist_evidence=save,
                max_prelude_s=max_prelude_s)
        except DefencePreludeInterrupted as exc:
            from .a1_graph_train import TrainingInterrupted
            raise TrainingInterrupted(str(exc)) from exc
        evidence["defence_prelude"] = prelude
        return obs

    return setup
