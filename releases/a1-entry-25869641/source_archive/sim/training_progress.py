"""Non-gating live training diagnostics; never change learning or termination."""
from collections import Counter
import json
import sys


def batch_progress(summary, results):
    by_opponent = {}
    reasons = Counter()
    for result in results:
        evidence = result.evidence
        kind = evidence.get('complete_curriculum_assignment', {}).get(
            'opponent_type', evidence.get('opponent_type', 'unknown'))
        counts = by_opponent.setdefault(str(kind), {'episodes': 0, 'full': 0, 'safety_prefix': 0})
        counts['episodes'] += 1
        counts['full'] += int(evidence.get('learning_mode') == 'complete_match')
        counts['safety_prefix'] += int(evidence.get('learning_mode') == 'safety_truncated_bootstrap')
        terminal = evidence.get('termination', {})
        if terminal.get('status') == 'safety_aborted':
            reasons[str(terminal.get('interruption_reason', 'unspecified'))] += 1
    budget = summary.get('physical_budget', {})
    return dict(status='training_progress_not_capability_certificate',
        completed_updates=summary.get('completed_updates'),
        completed_episodes=summary.get('completed_episodes'),
        completed_full_matches=summary.get('completed_full_matches'),
        truncated_prefixes=summary.get('truncated_prefixes'),
        charged_physical_seconds=budget.get('charged_budget_seconds'),
        learning_physical_seconds=budget.get('completed_learning_physical_seconds'),
        elapsed_wall_seconds=summary.get('elapsed_wall_seconds'),
        latest_batch_by_opponent=by_opponent,
        latest_batch_safety_reasons=dict(reasons), automatic_stop_or_retry=False)


def emit_progress(value, stream=None):
    """A missing/broken log stream cannot invalidate a committed checkpoint."""
    try:
        print(json.dumps(value, sort_keys=True, allow_nan=False),
              file=sys.stdout if stream is None else stream, flush=True)
    except Exception:
        return False
    return True


def publish_progress(summary, results, stream=None):
    """Optional formatting/serialization faults never invalidate training.

    Deliberate process interrupts are not swallowed. In production SIGINT and
    SIGTERM set StopRequest and are handled at a safe trainer boundary.
    """
    try:
        progress = batch_progress(summary, results)
        if not emit_progress(progress, stream):
            summary["progress_log_unavailable"] = True
            return False
        summary["last_progress"] = progress
        return True
    except Exception:
        # No call to arbitrary exception formatting while handling a broken
        # optional formatter. The mandatory checkpoint already exists.
        try:
            summary["progress_log_unavailable"] = True
        except Exception:
            pass
        return False
