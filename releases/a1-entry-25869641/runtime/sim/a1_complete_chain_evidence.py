"""Read-only evidence for actual A1 graph entry and subsequent opportunities.

This observer is NOT a controller, reward, teacher, readiness override, or motion
certificate. Call ``capture`` on real control boundaries, including before the
first request. Executor ``started``/``completed``/``recovered`` events remain
authoritative; requested IDs and elapsed reference time never imply completion.
Teacher preludes and post-first-settlement diagnostics are kept but cannot be
credited as an autonomous, competitive continuous chain.
"""
from __future__ import annotations

from collections import Counter
import copy
import math

import numpy as np


VERSION = "a1_actual_complete_chain_evidence_v1"
SLOTS = ("a1", "a2")
PHASES = ("interaction", "teacher_prelude", "diagnostic")


def _role(action_id, row):
    if action_id == 35:
        return "explicit_recovery"
    if row["kind"] == "attack":
        return "attack"
    if action_id in (7, 29, 31):
        return "defence"
    if action_id in (13, 16, 18, 24, 26, 30, 32):
        return "return"
    return "entry_or_transition"


def topology_inventory(env):
    """Return exact selected topology; static connectivity is not native proof.

    Uses the environment catalog (including a selected attack patch), never an
    old release curve. Recovery 35 is separately bound and is not a free edge.
    This function performs no reset, stepping, observation, or request.
    """
    identity = env.identity()
    subset = identity.get("action_subset", {})
    enabled = subset.get("effective_action_ids", range(len(env.action_names)))
    enabled = [int(i) for i in enabled if i]
    recovery_identity = identity.get("recovery_profile", {})
    recovery_profile = getattr(env, "recovery_profile", None)
    if not recovery_identity and recovery_profile is not None:
        recovery_identity = recovery_profile.identity()
    recover_id = getattr(env, "recover_action_id", None)
    # A preserved 35-output subset may expose its original IDs in metadata;
    # recovery is an appended, conditional selector, not an ordinary edge.
    if recover_id is not None and recovery_identity and recover_id not in enabled:
        enabled.append(int(recover_id))
    rows = []
    for i in enabled:
        name = env.action_names[i]
        if i == recover_id:
            config = recovery_identity.get("configuration", {})
            rows.append(dict(action_id=i, name=name, role="explicit_recovery",
                eligible_original_action_ids=list(config.get("eligible_original_action_ids", [])),
                start_guard="actual_blocked_original_end", end_guard="actual_original_start",
                duration_s=None, only_after_reference_finished_and_actual_unstable=True))
            continue
        row = env.catalog["actions"][name]
        rows.append(dict(action_id=i, name=name, role=_role(i, row), kind=row["kind"],
            start_guard=row["start_guard"], end_guard=row["end_guard"],
            duration_s=float(row["knot_time_s"][-1]-row["knot_time_s"][0])))
    return dict(version=VERSION, initial_guard=env.catalog["initial_guard"],
        enabled_action_ids=enabled, actions=rows, wait_action_id=0,
        readiness=dict(position_error_rad=.05, speed_rad_s=.10, dwell_s=.10),
        graph_only_not_motion_or_reaction_certificate=True,
        ordinary_path_examples={"left_attack": [25, 1, 26], "right_attack": [21, 3, 24],
            "upper_attack": [11, 5, 13], "left_defence": [15, 29, 30, 16],
            "right_defence": [17, 31, 32, 18], "high_defence": [7],
            "left_to_right_defence": [15, 29, 30, 16, 17, 31, 32, 18],
            "right_to_left_defence": [17, 31, 32, 18, 15, 29, 30, 16]},
        examples_are_topology_only_not_prescribed_learner_sequences=True,
        candidate_opponent_only_schedules={
            "left_then_right": [[25, 0.], [1, 3.6], [26, 17.],
                                [21, 20.], [3, 22.4], [24, 29.1]],
            "right_then_left": [[21, 0.], [3, 2.4], [24, 9.1],
                                [25, 20.], [1, 23.6], [26, 37.]]},
        schedule_scope="candidate not-before clocks, own actual-ready and mask required; no native or reaction certificate",
        recovery_scope="35 reverses only its explicitly eligible original edge; no generic escape")


class CompleteChainEvidence:
    """Observe one reset without injecting information into the learner.

    ``capture(env, observations, requested_actions=actions)`` is called BEFORE
    ``env.step(actions)`` to audit a proposed request, and again afterwards
    (without requested_actions) to ingest actual executor events and readiness.
    Pass the immutable first native settlement as ``first_match`` if a shadow
    evaluator continues afterwards. ``info``/``done`` can instead capture an
    ordinary terminal. All times in requests/observations are competitive;
    executor-event times and measured dwell are native.
    """

    def __init__(self, env, learner_slot="a1", *, controller_kind="unspecified"):
        if learner_slot not in SLOTS:
            raise ValueError("An explicit physical learner slot is required")
        if controller_kind not in ("unspecified", "learned_policy", "scripted_native_probe"):
            raise ValueError("Explicit controller attribution is required")
        self.learner_slot = learner_slot
        self.controller_kind = controller_kind
        self.topology = topology_inventory(env)
        self._rows = {row["action_id"]: row for row in self.topology["actions"]}
        self._ids = {name: i for i, name in enumerate(env.action_names)}
        self._cursors = {slot: 0 for slot in SLOTS}
        self._previous_native_s = None
        self._origin_s = None
        self._first_capture = True
        self._open = {slot: None for slot in SLOTS}
        self._availability_records = []
        self.events, self.spans, self.ready_states, self.requests = [], [], [], []
        self.errors = []
        self.first_match = None
        self.later_diagnostic = None
        self.technical_fault = None
        self.common_start_observed = False
        self.capture_count = 0
        self._last_ready_signature = None

    def _event(self, slot, raw, phase, native_s):
        event = copy.deepcopy(raw)
        when = float(event["time_s"])
        if not math.isfinite(when) or when > native_s+1e-7:
            self.errors.append("nonfinite_or_future_executor_event")
            return
        event.update(slot=slot, native_time_s=when, match_time_s=when-self._origin_s)
        if self._first_capture and when < native_s-1e-8:
            event["phase"] = "unobserved_prefix"
        else:
            event["phase"] = phase
        boundary = self._settlement_time()
        event["after_first_match"] = boundary is not None and event["match_time_s"] > boundary+1e-8
        kind = event["event"]
        if kind in ("started", "recovery_started"):
            action_id = self._ids[event["action"]]
            event["action_id"] = action_id
            old = self._open[slot]
            if old is not None:
                old["outcome"] = ("superseded_by_explicit_recovery" if kind == "recovery_started"
                                  else "overlapping_request_evidence_error")
                if kind != "recovery_started":
                    self.errors.append("overlapping_executor_starts")
            span = dict(slot=slot, action_id=action_id, action=event["action"],
                role=self._rows.get(action_id, {}).get("role", "disabled_or_unknown"),
                start_node=event.get("node"), start_match_s=event["match_time_s"],
                start_native_s=when, phase=event["phase"],
                after_first_match=event["after_first_match"], outcome="started_not_completed")
            if kind == "recovery_started":
                span["original_action_id"] = self._ids[event["original_action"]]
            self.spans.append(span)
            self._open[slot] = span
        elif kind in ("completed", "recovered"):
            opened = self._open[slot]
            expected_id = self._ids[event["action"]]
            if kind == "recovered":
                valid = opened is not None and opened.get("original_action_id") == expected_id
            else:
                valid = opened is not None and opened["action_id"] == expected_id
            if not valid:
                event["unmatched_completion"] = True
                # An observer attached after a prelude cannot invent its start.
            else:
                opened.update(outcome="recovered_actual_ready" if kind == "recovered" else "completed_actual_ready",
                    end_node=event["node"], end_native_s=when, end_match_s=event["match_time_s"],
                    completion_phase=event["phase"], completion_after_first_match=event["after_first_match"])
                self._open[slot] = None
        else:
            self.errors.append("unknown_executor_event:"+str(kind))
        self.events.append(event)

    def _settlement_time(self):
        if self.first_match is None:
            return None
        if "match_time_s" in self.first_match:
            return float(self.first_match["match_time_s"])
        return float(self.first_match["time_s"])-self._origin_s

    def capture(self, env, observations, *, phase="interaction", requested_actions=None,
                done=False, info=None, first_match=None):
        if phase not in PHASES:
            raise ValueError("Explicit interaction, teacher_prelude, or diagnostic phase required")
        if observations is None:
            observations = {slot: None for slot in SLOTS}
        if set(observations) != set(SLOTS):
            raise ValueError("Both physical slot observations are required")
        native_s = float(env.scene.data.time)
        own = observations[self.learner_slot]
        match_s = float(own["time_s"]) if own is not None else native_s-self._origin_s
        if self._origin_s is None:
            if own is None:
                raise ValueError("Initial observation is needed to establish the competitive clock")
            self._origin_s = native_s-match_s
        if self._previous_native_s is not None and native_s < self._previous_native_s-1e-8:
            raise ValueError("One observer may not span a reset or clock rewind")
        if not all(math.isfinite(x) for x in (native_s, match_s)):
            raise ValueError("Finite physical and competitive clocks required")
        if own is not None and abs(native_s-match_s-self._origin_s) > 1e-7:
            raise ValueError("Competitive/native clock origin changed")
        candidate = first_match if first_match is not None else info if done else None
        if candidate is not None and (candidate.get("status") == "invalid" or candidate.get("invalid")):
            self.technical_fault = copy.deepcopy(candidate)
            candidate = None
        if candidate is not None and self.first_match is None:
            self.first_match = copy.deepcopy(candidate)
            if "time_s" not in self.first_match and "match_time_s" not in self.first_match:
                self.first_match["match_time_s"] = match_s
        if self._first_capture:
            self.common_start_observed = bool(phase == "interaction" and abs(match_s) <= 1e-8
                and all(e.node == self.topology["initial_guard"] and e.active is None
                        and not e.events for e in env.executors.values()))
        for slot in SLOTS:
            executor = env.executors[slot]
            if len(executor.events) < self._cursors[slot]:
                raise ValueError("Executor log shrank; reset/replaced executor cannot continue this chain")
            for event in executor.events[self._cursors[slot]:]:
                self._event(slot, event, phase, native_s)
            self._cursors[slot] = len(executor.events)
        boundary = self._settlement_time()
        post_match = boundary is not None and match_s > boundary+1e-8
        if own is not None:
            e = env.executors[self.learner_slot]
            agent = env.scene.agents[self.learner_slot]
            q = np.asarray(env.scene.data.qpos)[agent["qpos_ids"]]
            velocity = np.asarray(env.scene.data.qvel)[agent["dof_ids"]]
            q_error = float(np.max(np.abs(q-e.nodes[e.node])))
            speed = float(np.max(np.abs(velocity)))
            dwell = 0. if e.stable_since_s is None else native_s-float(e.stable_since_s)
            actual_ready = bool(e.ready and e.active is None and not e.recovering
                and np.isfinite([q_error, speed, dwell]).all()
                and q_error <= .05+1e-10 and speed <= .10+1e-10 and dwell >= .10-1e-8)
            if bool(own["ready"]) != actual_ready:
                self.errors.append("reported_ready_disagrees_with_measured_position_speed_dwell")
            allowed = [int(i) for i in np.flatnonzero(np.asarray(own["mask"], dtype=bool)) if i]
            self._availability_records.append(dict(match_time_s=match_s, phase=phase,
                node=e.node, actual_ready=actual_ready, allowed_action_ids=allowed))
            signature = (actual_ready, e.node, tuple(allowed), phase, post_match)
            if actual_ready and signature != self._last_ready_signature:
                self.ready_states.append(dict(match_time_s=match_s, native_time_s=native_s,
                    node=e.node, allowed_action_ids=allowed, phase=phase, after_first_match=post_match,
                    measured_position_error_rad=q_error, measured_speed_rad_s=speed, measured_dwell_s=dwell))
            self._last_ready_signature = signature
            if requested_actions is not None:
                action = requested_actions[self.learner_slot]
                if type(action) not in (int, np.int32, np.int64):
                    raise ValueError("An actual integer learner request is required")
                if action:
                    legal = 0 <= action < len(own["mask"]) and bool(own["mask"][action])
                    self.requests.append(dict(action_id=int(action), match_time_s=match_s,
                        phase=phase, after_first_match=post_match, mask_legal=legal,
                        status="requested_awaiting_executor_event" if legal else "requested_unavailable_not_started"))
        self.capture_count += 1
        self._first_capture = False
        self._previous_native_s = native_s
        return self

    def finalize(self, *, first_match=None, later_diagnostic=None):
        """Attach referee evidence without rewriting the first settlement.

        A shadow evaluator may discover/normalize first-match metadata after
        earlier captures. ``report`` therefore reclassifies all rows by their
        physical event times, not by when this metadata was supplied.
        """
        if first_match is not None:
            if first_match.get("status") == "invalid" or first_match.get("invalid"):
                self.technical_fault = copy.deepcopy(first_match)
                first_match = None
        if first_match is not None:
            if self.first_match is not None and self.first_match != first_match:
                raise ValueError("First match is immutable; later diagnostics cannot replace it")
            self.first_match = copy.deepcopy(first_match)
        self.later_diagnostic = copy.deepcopy(later_diagnostic)
        return self.report()

    def report(self):
        """Return nonrewarding evidence, not an attack/parry quality verdict."""
        boundary = self._settlement_time()
        spans = copy.deepcopy(self.spans)
        ready_states = copy.deepcopy(self.ready_states)
        events = copy.deepcopy(self.events)
        for row in spans:
            row["after_first_match"] = boundary is not None and row["start_match_s"] > boundary+1e-8
            if "end_match_s" in row:
                row["completion_after_first_match"] = boundary is not None and row["end_match_s"] > boundary+1e-8
        for row in [*ready_states, *events]:
            row["after_first_match"] = boundary is not None and row["match_time_s"] > boundary+1e-8
        own = [row for row in spans if row["slot"] == self.learner_slot]
        eligible = [row for row in own if row["phase"] == "interaction" and not row["after_first_match"]]
        completed = [row for row in eligible if row["outcome"] in ("completed_actual_ready", "recovered_actual_ready")
                     and row.get("completion_phase") == "interaction" and not row.get("completion_after_first_match")]
        ready = [row for row in ready_states if row["phase"] == "interaction" and not row["after_first_match"]
                 and (boundary is None or row["match_time_s"] < boundary-1e-8)]
        available, node_ready = Counter(), Counter()
        for row in self._availability_records:
            if row["phase"] != "interaction" or (boundary is not None and row["match_time_s"] >= boundary-1e-8):
                continue
            if row["actual_ready"]:
                node_ready[row["node"]] += 1
            available.update(row["allowed_action_ids"])
        chains = []
        for index, semantic in enumerate(completed):
            if semantic["role"] not in ("attack", "defence"):
                continue
            after = completed[index+1:]
            returns = [row for row in after if row["role"] in ("return", "explicit_recovery")
                       and row["start_match_s"] >= semantic["end_match_s"]-1e-8]
            # A high parry is a closed edge; its actual completion is its return.
            if semantic["start_node"] == semantic["end_node"]:
                returns.insert(0, semantic)
            if not returns:
                continue
            returned = returns[0]
            opportunities = [row for row in ready if row["match_time_s"] >= returned["end_match_s"]-1e-8
                             and row["allowed_action_ids"]]
            if not opportunities:
                continue
            next_ready = opportunities[0]
            next_actions = [row for row in eligible if row["start_match_s"] >= next_ready["match_time_s"]-1e-8]
            prefix = [row for row in completed if row["end_match_s"] <= semantic["start_match_s"]+1e-8]
            cursor, continuous_prefix = self.topology["initial_guard"], True
            for row in prefix:
                if row["start_node"] != cursor:
                    continuous_prefix = False
                cursor = row["end_node"]
            teacher_prefix = any(row["phase"] != "interaction" and row["start_match_s"] <= semantic["start_match_s"]+1e-8 for row in own)
            autonomous = bool(self.common_start_observed and continuous_prefix and not teacher_prefix
                              and cursor == semantic["start_node"])
            chains.append(dict(common_start_observed=self.common_start_observed,
                semantic_action_id=semantic["action_id"], semantic_kind=semantic["role"],
                actual_semantic_completion_s=semantic["end_match_s"], return_action_id=returned["action_id"],
                actual_return_completion_s=returned["end_match_s"], next_legal_opportunity=copy.deepcopy(next_ready),
                next_started_action_id=next_actions[0]["action_id"] if next_actions else None,
                unassisted_common_start_execution=autonomous,
                autonomous_common_start_chain=bool(autonomous and self.controller_kind == "learned_policy"),
                physical_attack_or_parry_success="not_evaluated_by_graph_chain_observer"))
        branches = []
        for i, row in self._rows.items():
            action_spans = [x for x in eligible if x["action_id"] == i]
            count = available[i]
            if action_spans:
                status = "completed" if any(x in completed for x in action_spans) else "started_not_completed"
            elif count:
                status = "available_not_selected"
            elif i == 35:
                status = "conditional_recovery_not_observed_available"
            elif node_ready[row["start_guard"]]:
                status = "ready_node_visited_but_branch_mask_unavailable"
            else:
                status = "start_node_not_observed_ready_not_choice_failure"
            branches.append(dict(action_id=i, role=row["role"], status=status,
                available_control_boundary_observations=count,
                actual_started_requests=len(action_spans), actual_completed_requests=sum(x in completed for x in action_spans)))
        recovery = [row for row in eligible if row["role"] == "explicit_recovery"]
        recovery_followups = []
        for recovered in recovery:
            opportunities = ([row for row in ready if row["match_time_s"] >= recovered["end_match_s"]-1e-8]
                             if recovered in completed else [])
            opportunity = opportunities[0] if opportunities else None
            choices = ([row for row in eligible if row["start_match_s"] >= opportunity["match_time_s"]-1e-8]
                       if opportunity is not None else [])
            recovery_followups.append(dict(original_action_id=recovered["original_action_id"],
                recovery_start_s=recovered["start_match_s"], actual_ready_recovered=recovered in completed,
                next_legal_opportunity=copy.deepcopy(opportunity),
                next_started_action_id=choices[0]["action_id"] if choices else None))
        semantic_spans = [row for row in completed if row["role"] in ("attack", "defence")]
        side = {1: "left", 3: "right", 5: "upper", 7: "upper", 29: "left", 31: "right"}
        followups = []
        for previous, following in zip(semantic_spans, semantic_spans[1:]):
            middle = [row for row in completed if row["start_match_s"] >= previous["end_match_s"]-1e-8
                      and row["end_match_s"] <= following["start_match_s"]+1e-8]
            cursor, connected = previous["end_node"], True
            for row in middle:
                if row["start_node"] != cursor:
                    connected = False
                cursor = row["end_node"]
            connected = connected and cursor == following["start_node"]
            followups.append(dict(from_action_id=previous["action_id"], to_action_id=following["action_id"],
                from_kind=previous["role"], to_kind=following["role"],
                from_side=side.get(previous["action_id"]), to_side=side.get(following["action_id"]),
                connecting_completed_action_ids=[row["action_id"] for row in middle],
                actual_ready_connected=connected,
                left_right_switch=bool(connected and {side.get(previous["action_id"]), side.get(following["action_id"])} == {"left", "right"}),
                physical_attack_or_parry_success="not_evaluated_by_graph_chain_observer"))
        requests = copy.deepcopy(self.requests)
        for request in requests:
            request["after_first_match"] = boundary is not None and request["match_time_s"] > boundary+1e-8
            matches = [row for row in own if row["action_id"] == request["action_id"]
                       and abs(row["start_match_s"]-request["match_time_s"]) <= 1e-8]
            request["actual_executor_start_observed"] = bool(matches)
            if matches:
                request["status"] = matches[0]["outcome"]
        execution_chain = bool(any(row["unassisted_common_start_execution"] for row in chains)
                               and not self.errors and self.technical_fault is None)
        learned_chain = bool(execution_chain and self.controller_kind == "learned_policy")
        return dict(version=VERSION, learner_slot=self.learner_slot, controller_kind=self.controller_kind,
            capture_count=self.capture_count,
            common_start_observed=self.common_start_observed, first_match=copy.deepcopy(self.first_match),
            later_diagnostic=copy.deepcopy(self.later_diagnostic),
            technical_fault=copy.deepcopy(self.technical_fault),
            topology=copy.deepcopy(self.topology), events=events,
            spans=spans, ready_states=ready_states,
            requested_actions=requests, branch_evidence=branches,
            completed_competitive_chains=chains,
            completed_semantic_followups=followups,
            actual_ready_left_right_switches=sum(row["left_right_switch"] for row in followups),
            actual_ready_attack_to_defence=sum(row["actual_ready_connected"] and row["from_kind"] == "attack" and row["to_kind"] == "defence" for row in followups),
            actual_ready_defence_to_attack=sum(row["actual_ready_connected"] and row["from_kind"] == "defence" and row["to_kind"] == "attack" for row in followups),
            common_start_chain_observed=execution_chain,
            learned_policy_chain_observed=learned_chain,
            autonomous_common_start_chain_observed=learned_chain,
            explicit_recovery_started=len(recovery),
            explicit_recovery_actual_ready=sum(row in completed for row in recovery),
            explicit_recovery_followups=recovery_followups,
            evidence_errors=copy.deepcopy(self.errors), reward_changed=False,
            learner_sequence_prescribed_by_observer=False, training_controller_modified=False,
            teacher_prelude_excluded=True, post_first_match_excluded=True,
            attack_defence_effectiveness_certified=False,
            scope="actual graph execution and opportunities only; no reward, reaction, naturalness, or physical success certificate")
