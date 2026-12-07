"""Bounded, non-intervening recovery event-chain telemetry.

This module never selects actions, asks an executor to move, changes a mask,
solves physics or writes a file. Its output belongs in diagnostic ``info``, not
policy observations/rewards. Missing evidence remains explicitly unverified.
"""
from __future__ import annotations

from collections import Counter, deque
import copy
import math

import numpy as np


VERSION = "a1_recovery_event_chain_diagnostics_v1"
EVENT_LIMIT = 64
CHAIN_LIMIT = 16
ACCEPTED_EVENTS = frozenset(("recovery_started", "idle_displacement_recovery_started"))
COMPLETED_EVENTS = frozenset(("recovered", "idle_displacement_recovery_completed"))


def diagnostic_identity(enabled=True):
    return dict(version=VERSION, enabled=bool(enabled), event_limit_per_slot=EVENT_LIMIT,
        chain_limit_per_slot=CHAIN_LIMIT, output="info_only_never_policy_observation_or_reward",
        intervention=False, disk_access=False,
        success="accepted executor event, completed executor event and observed actual ready state",
        time_resolution="environment decision boundary; event native times retained separately")


class RecoveryDiagnostics:
    """Read existing state/events once per decision; retain bounded summaries."""
    def __init__(self, slots, *, event_limit=EVENT_LIMIT, chain_limit=CHAIN_LIMIT):
        if (type(event_limit) is not int or not 1 <= event_limit <= EVENT_LIMIT
                or type(chain_limit) is not int or not 1 <= chain_limit <= CHAIN_LIMIT):
            raise ValueError("Positive bounded diagnostic retention required")
        self.slots = tuple(slots)
        if len(set(self.slots)) != len(self.slots) or any(s not in ("a1", "a2") for s in self.slots):
            raise ValueError("Distinct concrete graph slots required")
        self.event_limit, self.chain_limit = event_limit, chain_limit
        self._origin = None
        self._states = {}
        self._generation = 0

    def _fresh(self):
        return dict(cursor=0, last=None, signature=None, next_chain=1,
            events=deque(maxlen=self.event_limit), chains=deque(maxlen=self.chain_limit),
            counts=Counter(), dropped_events=0, dropped_chains=0, last_error=None)

    def _emit(self, state, kind, time_s, **details):
        if len(state["events"]) == self.event_limit:
            state["dropped_events"] += 1
        state["events"].append(dict(kind=kind, time_s=float(time_s), **details))

    def _error(self, state, exc, time_s=0.):
        message = (type(exc).__name__+": "+str(exc))[:256]
        state["counts"]["diagnostic_error_samples"] += 1
        if state["last_error"] != message:
            self._emit(state, "diagnostic_error", time_s, error=message)
        state["last_error"] = message

    def reset(self, graph, observations):
        self._generation += 1
        self._done, self._native_status = False, None
        self._states = {slot:self._fresh() for slot in self.slots}
        if not self.slots:
            self._origin = 0.
            return
        try:
            self._origin = float(graph.scene.data.time)
            if not math.isfinite(self._origin):
                raise ValueError("Finite native diagnostic clock required")
            for slot in self.slots:
                state = self._states[slot]
                state["cursor"] = len(graph.executors[slot].events)
                try:
                    state["last"] = self._capture(graph, observations, slot)
                except Exception as exc:
                    self._error(state, exc)
        except Exception as exc:
            for state in self._states.values():
                self._error(state, exc)

    def _capture(self, graph, observations, slot):
        e, data = graph.executors[slot], graph.scene.data
        native_time = float(data.time)
        if not math.isfinite(native_time) or self._origin is None or native_time < self._origin:
            raise ValueError("Finite monotone diagnostic clock required")
        ids = graph.scene.agents[slot]
        q = np.asarray(data.qpos[ids["qpos_ids"]], dtype=float)
        v = np.asarray(data.qvel[ids["dof_ids"]], dtype=float)
        if q.shape != (7,) or v.shape != (7,) or not np.isfinite([q,v]).all():
            raise ValueError("Nonfinite/wrong-shaped native state: no diagnostic ready claim")
        node_error = float(np.max(np.abs(q-np.asarray(e.nodes[e.node]))))
        speed = float(np.max(np.abs(v)))
        own = None if observations is None else observations.get(slot)
        mask = None if own is None else np.asarray(own["mask"])
        if mask is not None and (mask.ndim != 1 or len(mask) <= 35 or mask.dtype.kind != "b"):
            raise ValueError("Boolean public action35 mask required")
        recovering = bool(e.recovering or getattr(e, "idle_recovery_active", False))
        actual_ready = bool(e.ready and e.active is None and not recovering
                            and node_error <= .05 and speed <= .1)
        feasibility = {}
        if observations is not None:
            query = getattr(e, "recovery_mask_diagnostics", None)
            if callable(query):
                # Existing API is an in-memory, own-state read. Never call
                # available/request/observe or alter executor flags here.
                raw = query(native_time)
                feasibility = {k:raw.get(k) for k in ("raw_recovery_eligible",
                    "effective_recovery_available", "rejection_reason", "recovery_origin",
                    "raw_idle_displacement_eligible", "idle_position_error_rad")}
        return dict(time_s=native_time-self._origin, native_time_s=native_time,
            node=str(e.node), active=None if e.active is None else str(e.active),
            ready=bool(e.ready), actual_ready_verified=actual_ready, recovering=recovering,
            reference_finished=bool(e.reference_finished), actual_node_error_rad=node_error,
            actual_speed_max_rad_s=speed, actual_q=q.tolist(),
            recovery35_available=None if mask is None else bool(mask[35]),
            ordinary_choice_available=None if mask is None else bool(np.any(mask[1:35])),
            public_action_idx=None if own is None else int(own["action_idx"]),
            feasibility=feasibility)

    def _chain(self, state):
        return state["chains"][-1] if state["chains"] else None

    def _consume_events(self, state, events, current):
        if len(events) < state["cursor"]:
            self._emit(state, "executor_event_cursor_rebased", current["time_s"])
            state["cursor"] = 0
        for event in events[state["cursor"]:]:
            kind = event.get("event")
            event_time = event.get("time_s")
            when = (float(event_time)-self._origin if isinstance(event_time, (int,float))
                    and not isinstance(event_time, bool) and math.isfinite(event_time)
                    else current["time_s"])
            if kind in ACCEPTED_EVENTS:
                if len(state["chains"]) == self.chain_limit:
                    state["dropped_chains"] += 1
                chain = dict(chain_id=state["next_chain"], accepted_time_s=when,
                    origin="idle_displacement" if kind.startswith("idle_") else "active_original",
                    original_action=event.get("original_action"),
                    origin_node=event.get("origin_node", event.get("node")),
                    accepted_executor_event=kind, completion_event_time_s=None,
                    actual_ready_time_s=None, actual_ready_verified=False,
                    subsequent_action=None, subsequent_action_time_s=None)
                state["next_chain"] += 1
                state["chains"].append(chain)
                state["counts"]["accepted_recovery_requests"] += 1
                self._emit(state, "accepted35", when, chain_id=chain["chain_id"], origin=chain["origin"])
            elif kind in COMPLETED_EVENTS:
                chain = self._chain(state)
                if chain is None or chain["completion_event_time_s"] is not None:
                    state["counts"]["unmatched_completion_events"] += 1
                    continue
                chain["completion_event_time_s"] = when
                self._emit(state, "completion_event_observed", when, chain_id=chain["chain_id"],
                           executor_event=kind)
            elif kind == "started":
                chain = self._chain(state)
                if (chain is not None and chain["actual_ready_verified"]
                        and chain["subsequent_action_time_s"] is None):
                    chain["subsequent_action"] = event.get("action")
                    chain["subsequent_action_time_s"] = when
                    state["counts"]["accepted_subsequent_actions"] += 1
                    self._emit(state, "accepted_subsequent_action", when, chain_id=chain["chain_id"],
                               action=event.get("action"))
        state["cursor"] = len(events)
        chain = self._chain(state)
        if (chain is not None and chain["completion_event_time_s"] is not None
                and not chain["actual_ready_verified"] and current["actual_ready_verified"]):
            chain.update(actual_ready_verified=True, actual_ready_time_s=current["time_s"],
                actual_ready_node=current["node"], actual_node_error_rad=current["actual_node_error_rad"],
                actual_speed_max_rad_s=current["actual_speed_max_rad_s"])
            state["counts"]["verified_actual_ready_after_recovery"] += 1
            self._emit(state, "verified_actual_ready", current["time_s"], chain_id=chain["chain_id"],
                       node=current["node"], error_rad=current["actual_node_error_rad"],
                       speed_rad_s=current["actual_speed_max_rad_s"])

    def _classify(self, state, current):
        f = current["feasibility"]
        if current.get("native_invalid"):
            return "native_invalid", None
        if current["recovering"]:
            return "executing_recovery", None
        chain = self._chain(state)
        if f.get("raw_recovery_eligible") and not f.get("effective_recovery_available"):
            return "mathematical_rejection", f.get("rejection_reason") or "unspecified_reference_rejection"
        if current["recovery35_available"]:
            return "available35_not_yet_selected", None
        if chain is not None and chain["subsequent_action_time_s"] is not None:
            if current["active"] == chain["subsequent_action"]:
                return "subsequent_action", None
        if chain is not None and chain["actual_ready_verified"] and current["actual_ready_verified"]:
            return "actual_ready_after_recovery", None
        if current["ordinary_choice_available"]:
            return "ordinary_choice_available", None
        if current["recovery35_available"] is None:
            return "no_public_observation", None
        reason = ("original_reference_still_running" if not current["reference_finished"]
                  else "idle_has_no_recovery_entry" if current["active"] is None
                  else "finished_original_has_no_recovery_entry")
        return "no_recovery_entry", reason

    def collect(self, graph, observations, actions, *, done=False, native_info=None):
        """Diagnostic failures are reported in telemetry, not raised into control."""
        for slot in self.slots:
            state = self._states[slot]
            try:
                previous = state["last"]
                if previous is not None and previous["recovery35_available"]:
                    state["counts"]["offered35_decisions"] += 1
                    if actions.get(slot) != 35:
                        state["counts"]["available35_not_selected_decisions"] += 1
                current = self._capture(graph, observations, slot)
                current["native_invalid"] = bool(native_info is not None and
                    (native_info.get("invalid") or native_info.get("status") == "invalid"))
                if current["native_invalid"]:
                    current["actual_ready_verified"] = False
                self._consume_events(state, graph.executors[slot].events, current)
                category, reason = self._classify(state, current)
                state["counts"][category+"_samples"] += 1
                signature = (category, reason, current["active"], current["node"])
                if state["signature"] != signature:
                    self._emit(state, "state_category_changed", current["time_s"], category=category, reason=reason)
                    state["signature"] = signature
                current.update(category=category, reason=reason)
                state["last"] = current
            except Exception as exc:
                self._error(state, exc, 0. if state["last"] is None else state["last"]["time_s"])
        self._done = bool(done)
        self._native_status = None if native_info is None else native_info.get("status")
        return self.snapshot()

    def snapshot(self):
        return dict(version=VERSION, generation=self._generation, graph_slots=list(self.slots),
            policy_observation=False, telemetry_only=True, intervention=False,
            done=bool(getattr(self, "_done", False)), native_status=getattr(self, "_native_status", None),
            slots={slot:dict(counts=dict(state["counts"]), current=copy.deepcopy(state["last"]),
                chains=copy.deepcopy(list(state["chains"])), events=copy.deepcopy(list(state["events"])),
                retained_event_limit=self.event_limit, retained_chain_limit=self.chain_limit,
                dropped_events=state["dropped_events"], dropped_chains=state["dropped_chains"],
                last_diagnostic_error=state["last_error"])
                for slot,state in self._states.items()},
            caveats=["No-entry while a reference is still running is not itself a deadlock.",
                "Offered but unselected35 is not proof that selecting it would be tactically best.",
                "A reference-feasible35 is not a guarantee of physical recovery.",
                "Completion is only verified when both an executor completion event and actual ready are observed."])
