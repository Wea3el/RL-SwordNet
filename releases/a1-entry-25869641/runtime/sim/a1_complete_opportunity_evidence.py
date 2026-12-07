"""Exact-case native opportunity audit, never learned or training admission.

An action graph definition is not evidence. This audit additionally checks the
recorded physical prefix through the intervention request, so a changed entry
cannot inherit a WAIT threat. It preserves early scores and late failures.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


VERSION = 'a1_complete_opportunity_evidence_v2'


def load_record(folder):
    folder = Path(folder).resolve()
    report = json.loads((folder / 'report.json').read_text())
    path = folder / 'trace.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != report.get('trace_sha256'):
        raise ValueError('Trace digest differs from recorded native evidence')
    with np.load(path, allow_pickle=False) as raw:
        trace = {key: raw[key].copy() for key in ('match_time_s', 'native_time_s', 'qpos', 'qvel')}
    n = len(trace['match_time_s'])
    if n < 2 or any(len(value) != n or not np.isfinite(value).all() for value in trace.values()) \
            or np.any(np.diff(trace['match_time_s']) <= 0) \
            or np.any(np.diff(trace['native_time_s']) <= 0):
        raise ValueError('Finite ordered actual native trace required')
    return report, trace


def prefix_proof(baseline, baseline_trace, response, response_trace):
    """Require identical actual states until a declared intervention is requested."""
    prefix = response.get('baseline_prefix_length')
    if type(prefix) is not int or prefix < 0:
        raise ValueError('Explicit nonnegative entry prefix length required')
    own_base, own_response = baseline.get('own_plan', []), response.get('own_plan', [])
    structural = own_base == own_response[:prefix] and len(own_base) == prefix
    requests = response.get('learner_requests', [])
    intervention = requests[prefix].get('time_s') if len(requests) > prefix else None
    request_match = baseline.get('learner_requests', [])[:prefix] == requests[:prefix]
    if not structural or not request_match or intervention is None:
        return dict(matched=False, structural_entry_match=structural,
                    requested_entry_match=request_match, intervention_match_s=intervention,
                    compared_states=0, reason='missing_intervention_or_different_entry')
    a = baseline_trace['match_time_s'] <= intervention + 1e-9
    b = response_trace['match_time_s'] <= intervention + 1e-9
    covered = all(trace['match_time_s'][0] <= 1e-9 and
                  trace['match_time_s'][-1] >= intervention-1e-9
                  for trace in (baseline_trace, response_trace))
    same = covered and int(a.sum()) == int(b.sum()) and int(a.sum()) >= 2 and all(
        np.array_equal(baseline_trace[key][a], response_trace[key][b]) for key in baseline_trace)
    return dict(matched=bool(same), structural_entry_match=structural,
                requested_entry_match=request_match, intervention_match_s=float(intervention),
                compared_states=int(a.sum()), prefix_covers_intervention=covered,
                exact_actual_state_comparison=True)


def audit_pair(baseline, baseline_trace, response, response_trace, *, minimum_force_n=.1,
               minimum_impulse_ns=.02, expected_region=None):
    """A passing result covers only this slot, onset, start and full window."""
    prefix = prefix_proof(baseline, baseline_trace, response, response_trace)
    keys = ('reference', 'delay_s', 'learner_slot', 'attacker_slot',
            'diagnostic_window_s', 'environment_identity', 'common_preparation',
            'native_origin_tick', 'implementation_sha256')
    matched = prefix['matched'] and all(baseline.get(k) == response.get(k) for k in keys)
    base_diag = baseline.get('opponent_diagnostics', {})
    response_diag = response.get('opponent_diagnostics', {})
    before_strike = base_diag.get('requests', [])[:2]
    same_attack = len(before_strike) == 2 and before_strike == response_diag.get('requests', [])[:2]
    first = baseline.get('first_match') or {}
    attacker = baseline.get('attacker_slot')
    if expected_region is None and baseline.get('reference', {}).get('name') in ('left', 'right', 'upper'):
        expected_region = baseline['reference']['name']
    if expected_region is not None and expected_region not in ('left', 'right', 'upper'):
        raise ValueError('Explicit physical scoring region required')
    first_regions = sorted({row[2] for row in baseline.get('entries', [])
                            if row[0] == first.get('native_tick') and row[1] == attacker})
    region_matches = expected_region is None or expected_region in first_regions
    threat = bool(matched and same_attack and not baseline.get('audit_error') and
                  first.get('status') == 'target_win' and first.get('winner') == attacker and region_matches)
    strike = next((r for r in base_diag.get('requests', []) if r.get('action_id') in (1, 3, 5)), None)
    lower = baseline.get('native_origin_tick', 0) + int(round(strike['time_s'] * 1000)) if strike else None
    upper = first.get('native_tick')
    response_first = response.get('first_match') or {}
    counter = response_first.get('status') == 'target_win' and response_first.get('winner') == response.get('learner_slot')
    if counter:
        upper = min(upper, response_first['native_tick']) if upper is not None else response_first['native_tick']
    samples = [r for r in response.get('contact_samples', []) if lower is not None and upper is not None
               and lower <= r['tick'] < upper]
    peak = max((r['peak_force_n'] for r in samples), default=0.)
    impulse = sum(r['sum_force_n'] * .001 for r in samples)
    contact = bool(peak >= minimum_force_n and impulse >= minimum_impulse_ns)
    no_entry = not any(row[1] == attacker for row in response.get('entries', []))
    graph = response.get('final_graph', {})
    returned = bool(response.get('learner_chain_completed') and response_diag.get('completed')
                    and set(graph) == {'a1', 'a2'} and all(g.get('ready') and g.get('action_idx') == 0
                    and g.get('node') == 'upright_side_ready' for g in graph.values()))
    clean = bool(response.get('status') == 'completed_diagnostic' and response.get('full_window_complete')
                 and not response.get('audit_error') and not response.get('foul_events')
                 and not response.get('mechanical_stops') and returned
                 and baseline.get('source_unchanged_during_case') and response.get('source_unchanged_during_case'))
    passed = bool(threat and contact and no_entry and clean)
    return dict(version=VERSION, actual_prefix=prefix, matched_case=bool(matched),
                same_attack_through_strike=same_attack, genuine_wait_threat=threat,
                expected_baseline_region=expected_region, actual_baseline_first_hit_regions=first_regions,
                baseline_region_matches=region_matches,
                prehit_peak_force_n=peak, prehit_impulse_ns=impulse,
                meaningful_prehit_contact=contact, no_attacker_entry=no_entry,
                complete_actual_return=returned, clean_full_declared_window=clean,
                exact_scripted_opportunity_verified=passed,
                preemptive_counterattack=bool(threat and counter and not contact),
                parry_then_counterattack=bool(passed and counter),
                evidence_scope='exact recorded native case; not a timing range, learned feedback or final capability',
                learned_capability=False, training_admission=False,
                first_match_unchanged=True, failure_or_late_leak_discarded=False)
