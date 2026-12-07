"""Bounded failure evidence; never changes a referee result or retries a batch."""
from __future__ import annotations

import copy
import math
import traceback

from .a1_common_preparation import CommonPreparationError
from .a1_defence_curriculum import DefencePreludeInterrupted
from .a1_graph_train import InvalidRound, TrainingInterrupted


VERSION = "a1_structured_failure_v1"
_STORAGE_STAGES = frozenset(("checkpoint_write",))
_WRITER_ERRORS = ("PytorchStreamWriter failed writing", "PytorchStreamWriter failed flushing",
                  "PytorchStreamWriter failed to write")


def _text(value, limit=8192):
    try:
        return str(value)[:limit]
    except BaseException:
        return "<unprintable diagnostic>"


def bounded(value, depth=0):
    """Convert diagnostic-only objects, including numpy values, without NaNs."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, str):
        return value[:8192]
    if depth >= 7:
        return "<diagnostic depth limit>"
    if isinstance(value, dict):
        rows = list(value.items())
        result = {_text(k, 256): bounded(v, depth+1) for k, v in rows[:64]}
        if len(rows) > 64:
            result["__diagnostic_items_omitted__"] = len(rows)-64
        return result
    if isinstance(value, (list, tuple)):
        if len(value) > 64:
            return dict(head=bounded(value[:32], depth+1), tail=bounded(value[-32:], depth+1),
                        __diagnostic_items_omitted__=len(value)-64)
        return [bounded(v, depth+1) for v in value]
    try:
        if callable(getattr(value, "tolist", None)):
            return bounded(value.tolist(), depth+1)
    except Exception:
        pass
    try:
        return repr(value)[:8192]
    except Exception:
        return "<unrepresentable diagnostic>"


def _chain(exc):
    nodes, seen, pending = [], set(), [(exc, "raised")]
    while pending and len(nodes) < 16:
        current, relation = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current)); nodes.append((current, relation))
        # Inspect context even when `raise ... from None` hides it in a traceback.
        for name in ("__cause__", "__context__"):
            child = getattr(current, name, None)
            if child is not None:
                pending.append((child, name))
    return nodes, bool(pending)


def _preparation_wrapper(exc):
    if not isinstance(exc, CommonPreparationError):
        return False
    details = exc.details
    if not isinstance(details, dict) or details.get("reason") != "preparation_protocol_error":
        return False
    infos = list(details.get("step_infos", []))
    if "original_info" in details:
        infos.append(details["original_info"])
    for info in infos:
        if not isinstance(info, dict) or info.get("status") != "ongoing" \
                or any(info.get(name) for name in ("invalid", "fault", "error", "evidence_fault",
                       "numerical_fault", "numerical_faults", "evidence_errors")) \
                or info.get("valid_for_reward", True) is not True:
            return False
    return True


def _describe_failure(exc, *, stage=None):
    attached = getattr(exc, "_a1_failure_details", None)
    if isinstance(attached, dict) and attached.get("version") == VERSION:
        return copy.deepcopy(attached)
    stage = stage or getattr(exc, "storage_stage", None)
    nodes, truncated = _chain(exc)
    has_unconfirmed_worker = any(isinstance(item, UnconfirmedWorkerInterruption) for item, _ in nodes)
    has_os_cause = any(isinstance(item, OSError) for item, _ in nodes)
    has_writer_error = any(type(item) is RuntimeError and
                           any(token in _text(item) for token in _WRITER_ERRORS)
                           for item, _ in nodes)
    rows, categories = [], []
    for item, relation in nodes:
        if isinstance(item, InvalidRound):
            category = "hard_invalidity"
        elif isinstance(item, UnconfirmedWorkerInterruption) or (has_unconfirmed_worker and isinstance(item, EOFError)):
            category = "unconfirmed_interruption"
        elif isinstance(item, (TrainingInterrupted, KeyboardInterrupt, DefencePreludeInterrupted)):
            category = "controlled_interruption"
        elif isinstance(item, TimeoutError):
            category = "hard_or_unknown"
        elif isinstance(item, OSError):
            category = "os_error"
        elif _preparation_wrapper(item):
            category = "preparation_wrapper"
        elif type(item) is RuntimeError and stage in _STORAGE_STAGES \
                and (any(token in _text(item) for token in _WRITER_ERRORS) or
                     ("unexpected pos " in _text(item) and (has_os_cause or has_writer_error))):
            category = "storage_writer_error"
        else:
            category = "hard_or_unknown"
        categories.append(category)
        row = dict(module=type(item).__module__, exception_type=type(item).__name__,
                   relation=relation, category=category, error=_text(item),
                   errno=getattr(item, "errno", None))
        for name in ("details", "record"):
            if hasattr(item, name):
                row[name] = bounded(getattr(item, name))
        rows.append(row)
    hard = truncated or any(value in ("hard_invalidity", "hard_or_unknown") for value in categories)
    io = any(value in ("os_error", "storage_writer_error") for value in categories)
    control = "controlled_interruption" in categories
    # A wrapper without a recognized underlying OS/control cause stays hard.
    unconfirmed = not hard and "unconfirmed_interruption" in categories
    operational = not hard and not unconfirmed and (io or control)
    classification = ("unconfirmed_worker_interruption" if unconfirmed else
                      "operational_storage_error" if operational and io else
                      "operational_interruption" if operational else "hard_invalidity")
    try:
        trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[:65536]
    except BaseException:
        trace = "<traceback formatting failed; original exception retained>"
    return dict(version=VERSION, classification=classification, operational=operational,
                unconfirmed_worker_state=unconfirmed,
                manual_evidence_review_required=unconfirmed,
                stage=stage, exception_type=type(exc).__name__, error=_text(exc),
                chain=rows, chain_truncated=truncated,
                traceback=trace,
                secondary_failures=[])


def describe_failure(exc, *, stage=None):
    """A diagnostic failure is itself untrusted, and must not mask the primary."""
    try:
        return _describe_failure(exc, stage=stage)
    except BaseException:
        return dict(version=VERSION, classification="hard_invalidity", operational=False,
                    stage=stage, exception_type=type(exc).__name__, error=_text(exc),
                    chain=[], chain_truncated=True, traceback="<failure evidence unavailable>",
                    secondary_failures=[], diagnostic_serialization_failed=True)


def attach_failure(exc, details):
    exc._a1_failure_details = copy.deepcopy(details)
    return exc


def add_secondary(primary, secondary, *, stage):
    details = describe_failure(primary)
    secondary_details = describe_failure(secondary, stage=stage)
    details.setdefault("secondary_failures", []).append(secondary_details)
    if unconfirmed_report(secondary_details) and (
            operational_report({**details, "secondary_failures": []}) or unconfirmed_report(details)):
        details.update(operational=False, classification="unconfirmed_worker_interruption",
                       unconfirmed_worker_state=True, manual_evidence_review_required=True)
    elif not operational_report(secondary_details) and not unconfirmed_report(secondary_details):
        details.update(operational=False, classification="hard_invalidity")
    attach_failure(primary, details)
    return details


def operational_report(details):
    return (isinstance(details, dict) and details.get("version") == VERSION
            and details.get("operational") is True and details.get("chain_truncated") is False
            and details.get("classification") in ("operational_storage_error", "operational_interruption")
            and isinstance(details.get("chain"), list) and bool(details["chain"])
            and all(row.get("category") in ("os_error", "controlled_interruption", "preparation_wrapper",
                                             "storage_writer_error") for row in details["chain"])
            and all(operational_report(value) for value in details.get("secondary_failures", [])))


def unconfirmed_report(details):
    """Process/transport evidence is missing, not certified invalid or resumable."""
    allowed = {"os_error", "controlled_interruption", "preparation_wrapper",
               "storage_writer_error", "unconfirmed_interruption"}
    return (isinstance(details, dict) and details.get("version") == VERSION
            and details.get("classification") == "unconfirmed_worker_interruption"
            and details.get("operational") is False and details.get("chain_truncated") is False
            and details.get("unconfirmed_worker_state") is True
            and details.get("manual_evidence_review_required") is True
            and isinstance(details.get("chain"), list) and bool(details["chain"])
            and all(row.get("category") in allowed for row in details["chain"])
            and all(operational_report(value) or unconfirmed_report(value)
                    for value in details.get("secondary_failures", [])))


def failure_disposition(details, *, has_durable_state):
    """Map evidence to a boundary without authorizing retries or unknown rows."""
    operational = operational_report(details)
    unconfirmed = unconfirmed_report(details)
    if operational:
        status, boundary, filename = ("interrupted_pending_batch_discarded",
            "operational_interruption_boundary", "interrupted.pt")
    elif unconfirmed:
        status, boundary, filename = ("stopped_for_unconfirmed_worker_review",
            "unconfirmed_worker_boundary_do_not_resume", "quarantined_boundary.pt")
    else:
        status, boundary, filename = ("failed_pending_batch_discarded",
            "hard_fault_boundary_do_not_resume", "failed_boundary.pt")
    return dict(status=status, boundary_status=boundary, boundary_filename=filename,
        operational=operational, unconfirmed=unconfirmed, automatic_retry=False,
        manual_operational_resume_allowed=bool(operational and has_durable_state),
        manual_review_required_before_any_resume=unconfirmed)


class UnconfirmedWorkerInterruption(RuntimeError):
    """A disappeared/closed worker is quarantined; never an automatic resume."""
    def __init__(self, message, *, failure=None):
        super().__init__(message)
        if failure is not None:
            if not unconfirmed_report(failure.get("failure_details")):
                raise ValueError("Explicit unconfirmed worker evidence required")
            self.failure = copy.deepcopy(failure)
            attach_failure(self, failure["failure_details"])


class OperationalRolloutFailure(TrainingInterrupted):
    """A proven OS/control interruption; whole pending batch remains discarded."""
    def __init__(self, message, *, failure):
        super().__init__(message)
        if not operational_report(failure.get("failure_details")):
            raise ValueError("Unproven worker interruption cannot be made resumable")
        self.failure = copy.deepcopy(failure)
        attach_failure(self, failure["failure_details"])


class ProvenStorageFailure(OSError):
    def __init__(self, original, *, stage):
        details = describe_failure(original, stage=stage)
        if not operational_report(details):
            raise ValueError("Unproven writer exception is not a storage interruption")
        super().__init__(_text(original))
        self.storage_stage = stage
        attach_failure(self, details)
