"""Eight-episode candidate exposure to completed-then-displaced idle states.

Only an explicit native teacher prefix is fixed. Match time/score and physical
state remain untouched at handoff; the learner subsequently chooses freely.
Coverage is measured, never forced, retried, rewarded or promoted to proof of
learning. The optional exit candidate is diagnostic-only, not train-admitted.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import time

import torch

from . import a1_stalemate_course as previous
from . import a1_idle_probe_course as probe
from . import a1_stagnation_evidence as stagnation
from .a1_stagnation_evidence import StagnationEvidence
from .a1_reward_contract import TIMED_CONTRACT_VERSION, validate_reward_step


VERSION = "a1_true_idle_teacher_prefix_course_v1"
SETUP_FACTORY = "sim.a1_true_idle_course:make_prefix_setup"
OPPONENT_FACTORY = "sim.a1_true_idle_course:make_opponent"
OLD_ENV_FACTORY = "sim.a1_idle_recovery_training:make_graph_env"
EXIT_ENV_FACTORY = "sim.a1_recovery_exit_candidate:make_graph_env"
SLOTS, MODES = previous.SLOTS, previous.MODES
PAIR_PATTERN = (("idle", "hold", 15000), ("still", "hold", 17800),
                ("idle", "recover_reenter", 15000), ("still", "recover_reenter", 17800))
EVALUATION_PAIRS = (("idle", "hold", 15200), ("still", "recover_reenter", 18000))
_ASSIGNMENT_KEYS = {"version", "pair_index", "learner_slot", "opponent_type",
                    "opponent_mode", "prefix_ticks", "coverage_kind"}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _requests(slot):
    other = SLOTS[1-SLOTS.index(slot)]
    return [dict(tick=0, actions={s:25 for s in SLOTS}),
            dict(tick=2100, actions={slot:1, other:0}),
            dict(tick=9580, actions={slot:0, other:1})]


class TrueIdleCurriculum:
    def __init__(self, max_episodes=8, *, environment_factory=OLD_ENV_FACTORY, diagnostic_only=False):
        if type(max_episodes) is not int or max_episodes != 8 or type(diagnostic_only) is not bool:
            raise ValueError("True-idle candidate is exactly eight paired episodes")
        if environment_factory not in (OLD_ENV_FACTORY, EXIT_ENV_FACTORY):
            raise ValueError("Explicit supported true-idle environment factory required")
        if environment_factory == EXIT_ENV_FACTORY and not diagnostic_only:
            raise ValueError("New exit environment is diagnostic-only until separate training authorization")
        self.source_path = Path(__file__).resolve()
        self._paths = dict(course=self.source_path, stagnation=Path(stagnation.__file__).resolve(),
            own_state_opponent=Path(previous.__file__).resolve(), probe=Path(probe.__file__).resolve())
        self._bytes = {k:p.read_bytes() for k,p in self._paths.items()}
        self._config = dict(max_episodes=8, max_updates=2, batch_episodes=4, pair_size=2, episode_s=30.,
            environment_factory=environment_factory, diagnostic_only=diagnostic_only,
            pair_pattern=[list(x) for x in PAIR_PATTERN], evaluation_pairs=[list(x) for x in EVALUATION_PAIRS],
            prefix_requests="both25@0; learner1@2.10; opponent1@9.58; otherwise WAIT",
            coverage="completed action1 then actual-ready then displaced idle; still also requires current 26-frame mutual low-speed window",
            coverage_miss="retain and report; no reset, retry, forced state or fabricated sample",
            teacher_prefix_enters_PPO=False, match_clock_or_score_reset=False,
            reward_contract=TIMED_CONTRACT_VERSION)
        self.source_sha256 = probe._digest(dict(sources={k:_sha(v) for k,v in self._bytes.items()}, configuration=self._config))

    @property
    def config(self):
        return copy.deepcopy(self._config)

    def validate_source(self):
        if any(path.read_bytes() != self._bytes[k] for k,path in self._paths.items()):
            raise ValueError("True-idle course/evidence/opponent source changed after construction")
        return self

    def identity(self):
        self.validate_source()
        return dict(version=VERSION, curriculum_sha256=self.source_sha256,
            implementation_sources_sha256={k:_sha(v) for k,v in self._bytes.items()}, configuration=self.config,
            full_A1_course=False, formal_training_admitted=False, action_reward=False,
            learned_capability_certified=False, historical_opportunity_identity_used=False,
            scope="bounded_true_idle_exposure_candidate", coverage_is_report_only=True)

    def validate_environment(self, env):
        from .a1_idle_recovery_training import VERSION as ADAPTER_VERSION
        from .coordinated_idle_recovery_candidate import OBSERVATION_VERSION
        from .timed_training import CONTACT_REVIEW_PATH, load_timed_profile
        identity = env.identity()
        names = identity.get("action_names", [])
        if (identity.get("factory") != self._config["environment_factory"]
                or identity.get("bounded_learning_adapter", {}).get("version") != ADAPTER_VERSION
                or identity.get("timed_scoring_profile") != load_timed_profile(CONTACT_REVIEW_PATH).identity()
                or identity.get("graph_observation_version") != OBSERVATION_VERSION
                or identity.get("coordinated_graph_slots") != list(SLOTS)
                or identity.get("public_observation_size") != 89 or identity.get("graph_feature_size") != 181
                or len(names) != 36 or any(names[i] != name for i,name in previous.ACTION_NAMES.items())):
            raise ValueError("True-idle course requires its exact two-graph shared 30-second environment")
        if self._config["environment_factory"] == EXIT_ENV_FACTORY:
            if not isinstance(identity.get("recovery_exit_subset_candidate"), dict) or not identity["recovery_exit_subset_candidate"]:
                raise ValueError("Explicit source-bound exit candidate identity required")
        return self

    def validate_timed_budget(self, completed_rounds, requested_rounds, episode_s,
                              min_choice_samples, max_wall_seconds):
        if self._config["diagnostic_only"]:
            raise ValueError("Diagnostic-only true-idle environment is not authorized for training")
        if (type(completed_rounds) is not int or completed_rounds not in (0, 4)
                or type(requested_rounds) is not int or requested_rounds != 4
                or type(episode_s) not in (int, float) or episode_s != 30.
                or type(min_choice_samples) is not int or not 1 <= min_choice_samples <= 100000
                or type(max_wall_seconds) not in (int, float) or not 0. < max_wall_seconds <= 1800.):
            raise ValueError("True-idle learning permits two four-episode batches only")

    def validate_assignment(self, assignment):
        if (not isinstance(assignment, dict) or set(assignment) != _ASSIGNMENT_KEYS
                or assignment["version"] != VERSION or assignment["learner_slot"] not in SLOTS
                or assignment["opponent_type"] != "factory" or type(assignment["pair_index"]) is not int
                or not 0 <= assignment["pair_index"] < 4
                or (assignment["coverage_kind"], assignment["opponent_mode"], assignment["prefix_ticks"]) != PAIR_PATTERN[assignment["pair_index"]]):
            raise ValueError("Exact true-idle training assignment required")
        return assignment

    def describe_assignment(self, assignment, env, selfplay_opponent=None):
        self.validate_assignment(assignment)
        if selfplay_opponent is not None:
            raise ValueError("True-idle course uses a declared own-state controller, not selfplay")
        result = build_worker_specs(assignment["learner_slot"], assignment["opponent_mode"], env,
            prefix_end_s=assignment["prefix_ticks"]*.001, curriculum=self)
        result["evidence_base"]["true_idle_assignment"] = copy.deepcopy(assignment)
        return result


def _load_spec(*, learner_slot, opponent_mode, prefix_end_s, expected_curriculum_identity, expected_source_sha256):
    if learner_slot not in SLOTS or opponent_mode not in MODES or not isinstance(expected_curriculum_identity, dict):
        raise ValueError("Explicit true-idle slot, mode and identity required")
    cfg = expected_curriculum_identity.get("configuration", {})
    course = TrueIdleCurriculum(cfg.get("max_episodes"), environment_factory=cfg.get("environment_factory"),
                               diagnostic_only=cfg.get("diagnostic_only"))
    ticks = previous._clock_tick(prefix_end_s)
    candidates = [x for x in PAIR_PATTERN+EVALUATION_PAIRS if x[1:] == (opponent_mode,ticks)]
    if (not candidates or expected_source_sha256 != _sha(Path(__file__).read_bytes())
            or course.identity() != expected_curriculum_identity):
        raise ValueError("True-idle source/configuration/mode/prefix differs from assigned version")
    return course, ticks, candidates[0][0]


class TrueIdleOpponent(previous.StalemateOpponent):
    """Same one-shot own-state policy as the previous explicit course."""
    def __init__(self, course, mode, ticks):
        super().__init__(course, mode, ticks)
        self._identity["true_idle_source_binding"] = dict(version=VERSION,
            implementation_sha256=_sha(Path(__file__).read_bytes()))


def make_opponent(*, env, **kwargs):
    course, ticks, _ = _load_spec(**kwargs)
    course.validate_environment(env)
    return TrueIdleOpponent(course, kwargs["opponent_mode"], ticks)


def _coverage(snapshot, learner_slot, kind):
    history = snapshot.get("history", {}).get(learner_slot, {})
    completed_ready_idle = bool(snapshot.get("verified") and history.get("first_displaced_idle") is not None)
    latest = snapshot.get("latest_frames", [])
    current = latest[-1].get("slots", {}).get(learner_slot, {}) if latest else {}
    current_idle = bool(completed_ready_idle and current.get("completed_then_ready_then_displaced_idle"))
    still = bool(snapshot.get("verified") and snapshot.get("current_mutual_low_speed_window")
                 and learner_slot in snapshot.get("current_true_idle_slots", []))
    return dict(kind=kind, reached=current_idle if kind=="idle" else still,
        completed_then_ready_then_displaced_idle=current_idle,
        current_mutual_low_speed_window=bool(snapshot.get("current_mutual_low_speed_window")),
        focal_true_idle_through_window=learner_slot in snapshot.get("current_true_idle_slots", []),
        evidence_verified=snapshot.get("verified") is True,
        status="covered" if (current_idle if kind=="idle" else still) else "coverage_miss",
        no_retry_or_reset=True)


def make_prefix_setup(**kwargs):
    course, end_tick, kind = _load_spec(**kwargs)
    selected_slot, mode = kwargs["learner_slot"], kwargs["opponent_mode"]
    def setup(*, env, obs, opponent, learner_slot, evidence, deadline,
              stop_request=None, persist_evidence=None, clock=time.monotonic):
        from .a1_graph_train import InvalidRound, TrainingInterrupted, _invalid_info, _plain, _UnresolvedContactAudit
        if learner_slot != selected_slot:
            raise ValueError("True-idle teacher prefix slot differs from assignment")
        course.validate_source(); course.validate_environment(env)
        if opponent.identity() != TrueIdleOpponent(course, mode, end_tick).identity():
            raise ValueError("True-idle prefix and fixed opponent identities differ")
        record = dict(version=VERSION, status="running", prefix_ticks=end_tick, coverage_kind=kind,
            learner_slot=learner_slot, opponent_mode=mode, start_tick=previous._observation_tick(obs),
            excluded_from_PPO=True, resets_after_common_start=0, steps=0, requests=[],
            reward_by_slot={s:0. for s in SLOTS}, scoring_events=[],
            score_before=copy.deepcopy(env.physics.timed_match.score),
            diagnostic_counters_reset=False, native_state_written=False)
        evidence["true_idle_teacher_prefix"] = record
        recorder, audit = StagnationEvidence(), _UnresolvedContactAudit()
        recorder.add(obs, env)
        record["unresolved_contact_audit"] = audit.summary
        requests, last_info = _requests(learner_slot), None
        try:
            if record["start_tick"] != 0:
                raise InvalidRound("True-idle prefix requires the common match origin")
            for tick in range(0, end_tick, 20):
                if stop_request is not None: stop_request.check()
                if clock() >= deadline:
                    raise TrainingInterrupted("wall_budget_during_true_idle_teacher_prefix")
                if previous._observation_tick(obs) != tick:
                    raise InvalidRound("True-idle teacher prefix clock is not contiguous")
                actions = {s:0 for s in SLOTS}
                for request in requests:
                    if request["tick"] == tick:
                        actions = copy.deepcopy(request["actions"])
                        for s, action in actions.items():
                            if not previous._mask(obs[s])[action]:
                                raise InvalidRound("Actual mask rejects the fixed true-idle prefix request")
                        record["requests"].append(copy.deepcopy(request))
                new, rewards, done, info = env.step(actions)
                record["steps"] += 1
                if _invalid_info(info):
                    record["last_info"] = _plain(info)
                    raise InvalidRound("Native invalidity during true-idle teacher prefix")
                validate_reward_step(rewards, done, info, contract_version=TIMED_CONTRACT_VERSION)
                audit.add(info.get("unresolved_contact_events"), info.get("tick"))
                recorder.add(new, env, native_info=info)
                for s in SLOTS: record["reward_by_slot"][s] += float(rewards[s])
                record["scoring_events"].extend(_plain(info.get("timed_events", [])))
                last_info = info
                record.update(score_after=_plain(info["score"]), end_tick=previous._observation_tick(new))
                if done: raise InvalidRound("True-idle prefix terminated before autonomous handoff")
                if record["end_tick"] != tick+20:
                    raise InvalidRound("True-idle prefix did not advance one real control interval")
                obs = new
                if persist_evidence is not None and record["steps"] % 50 == 0:
                    record["stagnation_evidence"] = recorder.snapshot()
                    persist_evidence(evidence)
            snapshot = recorder.snapshot()
            coverage = _coverage(snapshot, learner_slot, kind)
            record.update(status="complete_teacher_prefix", consumed_sim_seconds=end_tick*.001,
                remaining_match_seconds=30.-end_tick*.001, stagnation_evidence=snapshot,
                coverage=coverage, target_state_reached=coverage["reached"],
                target_state_reached_by_slot={s:_coverage(snapshot,s,kind)["reached"] for s in SLOTS},
                recovery_diagnostics_at_handoff=_plain(last_info.get("recovery_diagnostics")),
                own_state_at_handoff={s:{k:_plain(obs[s].get(k)) for k in
                    ("node_idx", "action_idx", "ready", "reference_finished", "recovery_available", "recovering")} for s in SLOTS})
            if record["requests"] != requests:
                raise InvalidRound("True-idle prefix did not execute exactly its three declared command times")
            course.validate_source()
            if persist_evidence is not None: persist_evidence(evidence)
            return obs
        except BaseException as exc:
            record.update(status="failed_teacher_prefix", error=f"{type(exc).__name__}: {exc}",
                          stagnation_evidence=recorder.snapshot())
            if persist_evidence is not None:
                try: persist_evidence(evidence)
                except Exception as secondary: record["evidence_save_error"] = f"{type(secondary).__name__}: {secondary}"
            raise
    return setup


def build_worker_specs(learner_slot, opponent_mode, env, *, prefix_end_s=15., curriculum=None):
    course = TrueIdleCurriculum() if curriculum is None else curriculum
    if not isinstance(course, TrueIdleCurriculum): raise ValueError("Explicit TrueIdleCurriculum required")
    course.validate_source(); course.validate_environment(env)
    kwargs = dict(learner_slot=learner_slot, opponent_mode=opponent_mode, prefix_end_s=prefix_end_s,
        expected_source_sha256=_sha(Path(__file__).read_bytes()), expected_curriculum_identity=course.identity())
    _, ticks, kind = _load_spec(**kwargs)
    opponent = make_opponent(env=env, **kwargs)
    return dict(learner_slot=learner_slot, opponent=dict(kind="factory", factory=OPPONENT_FACTORY,
        kwargs=copy.deepcopy(kwargs), identity_sha256=probe._digest(opponent.identity())),
        setup_spec=dict(factory=SETUP_FACTORY, kwargs=copy.deepcopy(kwargs)), reset_kwargs={},
        evidence_base=dict(true_idle_course_identity=course.identity(), true_idle_exposure=dict(
            coverage_kind=kind, opponent_mode=opponent_mode, prefix_ticks=ticks,
            held_out_prefix=(kind,opponent_mode,ticks) in EVALUATION_PAIRS,
            coverage_is_report_only=True)), strict_reward_contract=True,
        reward_contract_version=TIMED_CONTRACT_VERSION)


class TrueIdleSchedule:
    def __init__(self, curriculum):
        if not isinstance(curriculum, TrueIdleCurriculum): raise ValueError("Explicit TrueIdleCurriculum required")
        self.curriculum = curriculum.validate_source()
        self.history, self.pending = [], None
        self.totals = dict(episodes=0, interaction_ticks=0, teacher_prefix_ticks=0,
            common_preparation_ticks=0, charged_ticks=0, coverage_hits=0, coverage_misses=0,
            slot_episodes={s:0 for s in SLOTS}, mode_episodes={m:0 for m in MODES})

    def reserve_pair(self, generator):
        self.curriculum.validate_source()
        if not isinstance(generator, torch.Generator) or self.pending is not None or len(self.history)>=4:
            raise ValueError("Unreserved paired true-idle budget and explicit generator required")
        i = len(self.history); kind,mode,ticks = PAIR_PATTERN[i]
        self.pending = [dict(version=VERSION, pair_index=i, learner_slot=s, opponent_type="factory",
            opponent_mode=mode, prefix_ticks=ticks, coverage_kind=kind) for s in SLOTS]
        return copy.deepcopy(self.pending)

    def _validate_record(self, r, i):
        fields = {"pair_index","slots","opponent_mode","coverage_kind","prefix_ticks","interaction_ticks",
                  "common_preparation_ticks","charged_ticks","opponent_id","coverage_reached"}
        if (not isinstance(r,dict) or set(r)!=fields or type(r["pair_index"]) is not int or r["pair_index"]!=i
                or r["slots"]!=list(SLOTS) or (r["coverage_kind"],r["opponent_mode"],r["prefix_ticks"])!=PAIR_PATTERN[i]
                or not probe._sha_string(r["opponent_id"]) or not isinstance(r["coverage_reached"],list)
                or len(r["coverage_reached"])!=2 or any(type(v) is not bool for v in r["coverage_reached"])):
            raise ValueError("Exact true-idle pair record required")
        for field,lo,hi in (("interaction_ticks",1,30000-r["prefix_ticks"]),
                ("common_preparation_ticks",0,probe.MAX_PREPARATION_TICKS),("charged_ticks",1,90000)):
            vs=r[field]
            if not isinstance(vs,list) or len(vs)!=2 or any(type(v) is not int or not lo<=v<=hi for v in vs):
                raise ValueError("Invalid true-idle physical ticks")
        if any(c!=d+p+r["prefix_ticks"] for c,d,p in zip(r["charged_ticks"],r["interaction_ticks"],r["common_preparation_ticks"])):
            raise ValueError("True-idle charged/teacher/policy ticks do not reconcile")

    def _apply(self,r):
        self.totals["episodes"]+=2; self.totals["teacher_prefix_ticks"]+=2*r["prefix_ticks"]
        for field in ("interaction_ticks","common_preparation_ticks","charged_ticks"): self.totals[field]+=sum(r[field])
        for s in SLOTS:self.totals["slot_episodes"][s]+=1
        self.totals["mode_episodes"][r["opponent_mode"]]+=2
        self.totals["coverage_hits"]+=sum(r["coverage_reached"])
        self.totals["coverage_misses"]+=2-sum(r["coverage_reached"])

    def record_pair(self,assignments,evidences):
        self.curriculum.validate_source()
        if self.pending is None or assignments!=self.pending or not isinstance(evidences,(list,tuple)) or len(evidences)!=2:
            raise ValueError("Exact reserved true-idle pair and both evidences required")
        durations,preps,charges,ids,hits=[],[],[],[],[]
        for offset,(a,e) in enumerate(zip(assignments,evidences)):
            self.curriculum.validate_assignment(a)
            if not isinstance(e,dict):raise ValueError("True-idle evidence must be an object")
            p=e.get("true_idle_teacher_prefix",{}); term=e.get("termination",{})
            if (not isinstance(p,dict) or not isinstance(term,dict) or e.get("status")!="complete"
                    or e.get("learner_slot")!=a["learner_slot"] or e.get("true_idle_assignment")!=a
                    or e.get("true_idle_course_identity")!=self.curriculum.identity()
                    or e.get("round_index")!=2*a["pair_index"]+offset or e.get("opponent_type")!="factory"
                    or not probe._sha_string(e.get("opponent_id")) or e.get("reward_contract")!=TIMED_CONTRACT_VERSION
                    or term.get("terminal") is not True or any(term.get(k) for k in ("invalid","numerical_fault","evidence_fault"))
                    or term.get("status") in ("invalid","invalid_round","numerical_fault","evidence_fault")
                    or p.get("status")!="complete_teacher_prefix" or p.get("excluded_from_PPO") is not True
                    or p.get("start_tick")!=0 or p.get("end_tick")!=a["prefix_ticks"] or p.get("prefix_ticks")!=a["prefix_ticks"]
                    or p.get("requests")!=_requests(a["learner_slot"]) or p.get("steps")!=a["prefix_ticks"]//20):
                raise ValueError("True-idle episode does not match its assigned real prefix")
            snapshot=p.get("stagnation_evidence",{})
            if (not isinstance(snapshot,dict) or snapshot.get("version")!=stagnation.VERSION
                    or p.get("coverage")!=_coverage(snapshot,a["learner_slot"],a["coverage_kind"])
                    or p.get("target_state_reached") is not p["coverage"]["reached"]):
                raise ValueError("True-idle coverage must reflect the recorded evidence, including misses")
            d=probe._ticks(e.get("duration_s"),"policy interval",positive=True)
            setup=probe._ticks(e.get("setup_sim_seconds"),"teacher prefix",positive=True)
            prep=probe._ticks(e.get("common_preparation_sim_seconds"),"common preparation")
            match=probe._ticks(e.get("match_sim_seconds"),"match",positive=True)
            charged=probe._ticks(e.get("charged_physical_seconds"),"charged",positive=True)
            if setup!=a["prefix_ticks"] or d+setup!=match or match+prep!=charged or type(e.get("steps")) is not int or e["steps"]!=(d+19)//20:
                raise ValueError("True-idle actual interval/teacher/charged/step ledger mismatch")
            durations.append(d);preps.append(prep);charges.append(charged);ids.append(e["opponent_id"]);hits.append(p["coverage"]["reached"])
        if ids[0]!=ids[1]:raise ValueError("True-idle pair must use the same declared own-state opponent")
        a=assignments[0]
        r=dict(pair_index=len(self.history),slots=list(SLOTS),opponent_mode=a["opponent_mode"],coverage_kind=a["coverage_kind"],
            prefix_ticks=a["prefix_ticks"],interaction_ticks=durations,common_preparation_ticks=preps,
            charged_ticks=charges,opponent_id=ids[0],coverage_reached=hits)
        self._validate_record(r,len(self.history));self._apply(r);self.history.append(r);self.pending=None

    def state_dict(self):
        self.curriculum.validate_source()
        if self.pending is not None:raise ValueError("Cannot checkpoint an incomplete true-idle pair")
        return dict(version=VERSION,curriculum_sha256=self.curriculum.source_sha256,completed_rounds=2*len(self.history),
                    history=copy.deepcopy(self.history),totals=copy.deepcopy(self.totals))

    def load_state_dict(self,state,expected_rounds):
        self.curriculum.validate_source()
        if (not isinstance(state,dict) or set(state)!={"version","curriculum_sha256","completed_rounds","history","totals"}
                or state["version"]!=VERSION or state["curriculum_sha256"]!=self.curriculum.source_sha256
                or type(expected_rounds) is not int or expected_rounds<0 or expected_rounds%2 or expected_rounds>8
                or type(state["completed_rounds"]) is not int or state["completed_rounds"]!=expected_rounds
                or not isinstance(state["history"],list) or 2*len(state["history"])!=expected_rounds):
            raise ValueError("Exact true-idle complete-boundary checkpoint required")
        fresh=TrueIdleSchedule(self.curriculum)
        for i,r in enumerate(state["history"]):fresh._validate_record(r,i);fresh._apply(r);fresh.history.append(copy.deepcopy(r))
        if probe._digest(fresh.totals)!=probe._digest(state["totals"]):raise ValueError("True-idle aggregate ledger differs from records")
        self.history,self.totals,self.pending=fresh.history,fresh.totals,None
