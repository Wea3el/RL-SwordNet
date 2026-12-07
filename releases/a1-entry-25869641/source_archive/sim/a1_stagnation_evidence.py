"""Bounded, read-only 20 ms evidence for a genuinely displaced idle state.

This is a diagnostic, not a controller, observation feature, reward or stop
rule.  A missing sample breaks a window; it is never interpolated.  Reported
continuity is on the 20 ms sampling grid, not a claim about every native tick.
"""
from __future__ import annotations

from collections import deque
import copy
import math

import numpy as np


VERSION = "a1_stagnation_read_only_20ms_evidence_v1"
SLOTS = ("a1", "a2")
ACTION1 = "cut_down_left_to_right"
SAMPLE_TICKS = 20
WINDOW_FRAMES = 26
WINDOW_SECONDS = .5
LOW_SPEED_RAD_S = .01
POSITION_ERROR_RAD = .05


def _tick(seconds):
    if isinstance(seconds, (bool, np.bool_)) or not isinstance(seconds, (int, float, np.integer, np.floating)):
        raise ValueError("A finite numeric clock is required")
    seconds = float(seconds)
    value = round(seconds * 1000.)
    if not math.isfinite(seconds) or value < 0 or abs(seconds-value*.001) > 1e-7:
        raise ValueError("Clock is not on the existing millisecond grid")
    return value


def _boolean(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("Actual Boolean " + name + " is required")
    return bool(value)


def _graph(value):
    """Read wrapper links only; do not call reset/observe/available/target."""
    pending, seen = [value], set()
    while pending and len(seen) < 12:
        item = pending.pop(0)
        if id(item) in seen:
            continue
        seen.add(id(item))
        if hasattr(item, "scene") and hasattr(item, "executors"):
            if set(getattr(item, "executors", {})) == set(SLOTS):
                return item
        for name in ("env", "physics", "graph"):
            child = getattr(item, name, None)
            if child is not None:
                pending.append(child)
    raise ValueError("Both actual graph executors are required")


class StagnationEvidence:
    """One recorder per continuous match; instantiate anew after a reset.

    ``add(observations, graph_or_env, native_info=info)`` returns whether that
    sample was valid and reuses same-tick existing feasibility when available.
    Optional evidence errors are bounded and do not raise into training.
    A duplicate/rewound clock, reset executor or discarded event history makes
    the record unverified; subsequent samples cannot repair that provenance.
    ``snapshot()`` returns independent JSON-compatible data and does no I/O.
    """
    def __init__(self):
        self._recent = deque(maxlen=WINDOW_FRAMES)
        self._first = None
        self._first_idle = None
        self._origin = None
        self._last_tick = None
        self._objects = None
        self._diagnostic_generation = None
        self._verified = True
        self._counts = dict(add_calls=0, valid_samples=0, diagnostic_errors=0,
                            missing_sample_gaps=0, complete_mutual_low_speed_windows=0)
        self._last_error = None
        self._history = {s:dict(cursor=0, completed_action1_count=0,
            completion_time_s=None, actual_ready_time_s=None,
            first_displaced_idle=None) for s in SLOTS}

    def _capture(self, observations, graph, native_info):
        if isinstance(native_info, dict) and (native_info.get("invalid") or native_info.get("status") == "invalid"):
            raise ValueError("Native invalidity cannot certify stagnation or actual ready")
        generation = None
        if isinstance(native_info, dict):
            generation = native_info.get("recovery_diagnostics", {}).get("generation")
            if generation is not None and (type(generation) is not int or generation < 1):
                raise ValueError("Malformed recovery-diagnostic generation")
            if (self._diagnostic_generation is not None and generation is not None
                    and generation != self._diagnostic_generation):
                raise ValueError("Recovery diagnostic counters reset during continuous evidence")
        if not isinstance(observations, dict) or any(s not in observations for s in SLOTS):
            raise ValueError("Both current public observations are required")
        ticks = [_tick(observations[s]["time_s"]) for s in SLOTS]
        if ticks[0] != ticks[1]:
            raise ValueError("Shared public clocks differ")
        tick = ticks[0]
        native = float(graph.scene.data.time)
        if not math.isfinite(native):
            raise ValueError("Nonfinite native clock")
        origin = native-tick*.001
        if self._origin is not None and abs(origin-self._origin) > 1e-7:
            raise ValueError("Native/public clock origin changed")
        objects = (id(graph.scene.data), *(id(graph.executors[s]) for s in SLOTS))
        if self._objects is not None and objects != self._objects:
            raise ValueError("Native data/executors reset during continuous evidence")
        if self._last_tick is not None and tick <= self._last_tick:
            raise ValueError("Duplicate or rewound sample clock")
        frame = dict(tick=tick, time_s=tick*.001, native_time_s=native, slots={})
        history = copy.deepcopy(self._history)
        for slot in SLOTS:
            e, obs, ids = graph.executors[slot], observations[slot], graph.scene.agents[slot]
            q = np.asarray(graph.scene.data.qpos[ids["qpos_ids"]], dtype=float)
            v = np.asarray(graph.scene.data.qvel[ids["dof_ids"]], dtype=float)
            node_q = np.asarray(e.nodes[e.node], dtype=float)
            end_node = e.actions[ACTION1].end_node
            if any(x.shape != (7,) for x in (q, v, node_q)) or not np.isfinite([q, v, node_q]).all():
                raise ValueError("Finite seven-joint actual state and node are required")
            ready = _boolean(e.ready, "executor ready")
            recovering = _boolean(e.recovering, "executor recovering") or bool(getattr(e, "idle_recovery_active", False))
            reference_finished = _boolean(e.reference_finished, "reference finished")
            if _boolean(obs["ready"], "public ready") != ready:
                raise ValueError("Public/executor ready disagree")
            if _boolean(obs["recovering"], "public recovering") != recovering:
                raise ValueError("Public/executor recovering disagree")
            mask = np.asarray(obs["mask"])
            if mask.shape != (36,) or mask.dtype.kind != "b" or not mask[0]:
                raise ValueError("Actual 36-action Boolean mask is required")
            available = bool(mask[35])
            if _boolean(obs["recovery_available"], "public recovery available") != available:
                raise ValueError("Public recovery flag/mask disagree")
            error, speed = float(np.max(np.abs(q-node_q))), float(np.max(np.abs(v)))
            raw = {}
            if isinstance(native_info, dict):
                diagnostics = native_info.get("recovery_diagnostics", {}).get("slots", {}).get(slot, {})
                current = diagnostics.get("current") or {}
                measured = current.get("native_time_s")
                if (not diagnostics.get("last_diagnostic_error")
                        and isinstance(measured, (int, float)) and math.isfinite(measured)
                        and abs(measured-native) <= 1e-7):
                    raw = current.get("feasibility") or {}
            # Reuse the normal environment's already-calculated feasibility.
            # Without it, query only a genuinely displaced idle candidate, not
            # every busy/ordinary tick or an expensive new polynomial path.
            if (not raw and e.active is None and not ready and not recovering
                    and e.node == end_node and error > POSITION_ERROR_RAD):
                query = getattr(e, "recovery_mask_diagnostics", None)
                raw = query(native) if callable(query) else {}
            if not isinstance(raw, dict):
                raise ValueError("Recovery feasibility diagnostics must be a dictionary")
            raw_eligible = raw.get("raw_recovery_eligible")
            effective = raw.get("effective_recovery_available")
            if raw_eligible is not None:
                raw_eligible = _boolean(raw_eligible, "raw recovery eligibility")
            if effective is not None and _boolean(effective, "effective recovery availability") != available:
                raise ValueError("Feasibility/public recovery mask disagree")
            state = history[slot]
            if not isinstance(e.events, list) or len(e.events) < state["cursor"]:
                raise ValueError("Executor event history was reset or discarded")
            for event in e.events[state["cursor"]:]:
                if not isinstance(event, dict):
                    raise ValueError("Malformed executor event")
                value = event["time_s"]
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                    raise ValueError("Executor event needs an actual numeric time")
                event_time = float(value)
                if not math.isfinite(event_time) or event_time < origin-1e-7 or event_time > native+1e-7:
                    raise ValueError("Executor event is outside the observed match history")
                if event.get("event") == "completed" and event.get("action") == ACTION1:
                    if event.get("node") != end_node:
                        raise ValueError("Completed action1 event has a wrong destination")
                    state.update(completion_time_s=event_time-origin, actual_ready_time_s=None)
                    state["completed_action1_count"] += 1
            state["cursor"] = len(e.events)
            actual_ready = bool(ready and e.active is None and not recovering
                                and error <= POSITION_ERROR_RAD and speed <= .1)
            if (actual_ready and e.node == end_node and state["completion_time_s"] is not None
                    and state["completion_time_s"] <= tick*.001+1e-7):
                if state["actual_ready_time_s"] is None:
                    state["actual_ready_time_s"] = tick*.001
            idle = bool(e.active is None and not ready and not recovering and reference_finished
                and e.node == end_node and int(obs["action_idx"]) == 0
                and error > POSITION_ERROR_RAD and available)
            true_idle = bool(idle and state["completion_time_s"] is not None
                and state["actual_ready_time_s"] is not None
                and state["actual_ready_time_s"] < tick*.001-1e-7)
            row = dict(node=str(e.node), active=e.active, ready=ready, recovering=recovering,
                reference_finished=reference_finished, public_action_idx=int(obs["action_idx"]),
                q=q.tolist(), qvel=v.tolist(), node_error_rad=error, speed_max_rad_s=speed,
                action1_end_node=str(end_node), raw_recovery_eligible=raw_eligible,
                recovery35_available=available, rejection_reason=raw.get("rejection_reason"),
                actual_ready_verified=actual_ready, displaced_idle_candidate=idle,
                completed_then_ready_then_displaced_idle=true_idle)
            frame["slots"][slot] = row
            if true_idle and state["first_displaced_idle"] is None:
                state["first_displaced_idle"] = dict(time_s=tick*.001,
                    completed_action1_time_s=state["completion_time_s"],
                    actual_ready_time_s=state["actual_ready_time_s"], node_error_rad=error,
                    recovery35_available=True, active=None, public_action_idx=0)
        return frame, history, origin, objects, generation

    def add(self, observations, graph_or_env, *, native_info=None):
        self._counts["add_calls"] += 1
        try:
            frame, history, origin, objects, generation = self._capture(observations, _graph(graph_or_env), native_info)
        except Exception as exc:
            self._verified = False
            self._counts["diagnostic_errors"] += 1
            self._last_error = (type(exc).__name__+": "+str(exc))[:256]
            self._recent.clear()
            return False
        if self._last_tick is not None and frame["tick"]-self._last_tick != SAMPLE_TICKS:
            self._counts["missing_sample_gaps"] += 1
            self._recent.clear()
        self._history, self._origin, self._objects = history, origin, objects
        if generation is not None:
            self._diagnostic_generation = generation
        self._last_tick = frame["tick"]
        self._counts["valid_samples"] += 1
        self._recent.append(frame)
        if self._full_window():
            self._counts["complete_mutual_low_speed_windows"] += 1
            if self._first is None:
                self._first = copy.deepcopy(list(self._recent))
            idle_slots = [s for s in SLOTS if all(f["slots"][s]["completed_then_ready_then_displaced_idle"] for f in self._recent)]
            if idle_slots and self._first_idle is None:
                self._first_idle = dict(idle_slots=idle_slots, frames=copy.deepcopy(list(self._recent)))
        return True

    def _full_window(self):
        return bool(len(self._recent) == WINDOW_FRAMES
            and self._recent[-1]["tick"]-self._recent[0]["tick"] == 500
            and all(not f["slots"][s]["ready"] and f["slots"][s]["speed_max_rad_s"] <= LOW_SPEED_RAD_S
                    for f in self._recent for s in SLOTS))

    def snapshot(self):
        full = self._full_window()
        return copy.deepcopy(dict(version=VERSION, verified=self._verified,
            telemetry_only=True, intervention=False, policy_observation=False,
            sample_period_s=.02, window_frames=WINDOW_FRAMES, window_seconds=WINDOW_SECONDS,
            maximum_speed_rad_s=LOW_SPEED_RAD_S, sampling_scope="20ms_grid_not_every_native_tick",
            counts=self._counts, last_error=self._last_error,
            observed_recovery_diagnostic_generation=self._diagnostic_generation,
            current_mutual_low_speed_window=bool(full and self._verified),
            current_true_idle_slots=([s for s in SLOTS if all(f["slots"][s]["completed_then_ready_then_displaced_idle"]
                for f in self._recent)] if full and self._verified else []),
            first_complete_window=self._first, first_true_idle_mutual_window=self._first_idle,
            latest_frames=list(self._recent), history=self._history,
            capability_certified=False, automatic_reset=False))
