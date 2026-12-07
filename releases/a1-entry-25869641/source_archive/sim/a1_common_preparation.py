"""Opt-in native preparation; never reset native time or contact histories.

Both players hold their initial references until physically settled. Competitive
observations have their own origin, but scorer/contact event ticks remain native.
This changes environment identity and does not certify any learned capability.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, is_dataclass
import hashlib
import math
from pathlib import Path

import numpy as np

SLOTS = ("a1", "a2")
VERSION = "common_native_preparation_v1"
PUBLIC_SIZE = 83
REMAINING_INDEX = 76
PHYSICS_DT = .001


class CommonPreparationError(RuntimeError):
    def __init__(self, details):
        self.details = copy.deepcopy(details)
        super().__init__(str(self.details))


class CommonPreparationEnv:
    """Wrap graph/graph, graph/continuous or continuous/continuous native envs.

    ``last_preparation`` records otherwise unrewarded preparation interaction for
    the training budget. Callers must charge it; it is not a PPO transition.
    ``info['time_s']`` and existing event ticks are deliberately NOT rewritten.
    """
    decision_dt = .02

    def __init__(self, env, *, max_prepare_s=2., position_tolerance_rad=.05,
                 speed_tolerance_rad_s=.10, stable_s=.10):
        if isinstance(env, CommonPreparationEnv):
            raise ValueError("Common preparation cannot be nested")
        values = (max_prepare_s, position_tolerance_rad, speed_tolerance_rad_s, stable_s)
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float))
               or not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError("Finite positive preparation bounds required")
        if max_prepare_s < stable_s or abs(max_prepare_s/.02-round(max_prepare_s/.02)) > 1e-8:
            raise ValueError("Preparation bound must cover dwell and align to 20ms")
        self.env = env
        self.physics = getattr(env, "physics", env)
        self.max_prepare_s = float(max_prepare_s)
        self.position_tolerance_rad = float(position_tolerance_rad)
        self.speed_tolerance_rad_s = float(speed_tolerance_rad_s)
        self.stable_s = float(stable_s)
        self._episode_ticks = int(self.physics.episode_ticks)
        if self._episode_ticks <= 0 or self._episode_ticks != self.physics.episode_ticks:
            raise ValueError("Positive integral competitive episode ticks required")
        if abs(float(self.physics.scene.model.opt.timestep)-PHYSICS_DT) > 1e-12:
            raise ValueError("Preparation wrapper requires the existing 1ms native clock")
        if abs(float(getattr(env, "decision_dt", .02))-.02) > 1e-12:
            raise ValueError("Preparation wrapper requires the existing 20ms decision clock")
        self._active = False
        self._origin_tick = 0
        self._origin_time = 0.
        self.last_preparation = None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    @property
    def scene(self):
        return self.physics.scene

    def _base_identity(self):
        identity = getattr(self.env, "identity", None)
        if callable(identity):
            return copy.deepcopy(identity())
        identity = getattr(self.env, "contract_identity", None)
        if identity is not None:
            return copy.deepcopy(identity)
        cfg = getattr(self.physics, "cfg", None)
        if not is_dataclass(cfg) or not hasattr(self.physics, "meta"):
            raise ValueError("Underlying environment must expose its identity or dataclass config and scene metadata")
        return dict(environment_type=type(self.env).__name__, config=asdict(cfg),
                    scene_metadata=copy.deepcopy(self.physics.meta))

    @property
    def contract_identity(self):
        result = self._base_identity()
        result["common_preparation"] = dict(
            version=VERSION,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            max_prepare_s=self.max_prepare_s,
            position_tolerance_rad=self.position_tolerance_rad,
            speed_tolerance_rad_s=self.speed_tolerance_rad_s,
            stable_s=self.stable_s, competitive_episode_ticks=self._episode_ticks,
            native_timestep_s=PHYSICS_DT, decision_dt_s=self.decision_dt,
            native_time_and_event_ticks_preserved=True,
            competitive_observation_time_origin="end_of_native_preparation",
            public_remaining_index=REMAINING_INDEX,
            preparation_interaction_must_be_charged=True,
            policy_actions_during_preparation=False,
            changes_reward_or_terminal_rules=False)
        return result

    def identity(self):
        return self.contract_identity

    def _read_observations(self):
        return {slot: self.env.observe(slot) for slot in SLOTS}

    @staticmethod
    def _public(observation):
        value = observation.get("public") if isinstance(observation, dict) else observation
        arr = np.asarray(value)
        if arr.shape != (PUBLIC_SIZE,) or arr.dtype.kind not in "fi" or not np.isfinite(arr).all():
            raise ValueError("Exactly 83 finite physical observation fields required")
        return arr

    def _zero_actions(self, observations):
        if not isinstance(observations, dict) or set(observations) != set(SLOTS):
            raise ValueError("Both physical slot observations required")
        result = {}
        for slot in SLOTS:
            observation = observations[slot]
            self._public(observation)
            if isinstance(observation, dict):
                mask = np.asarray(observation.get("mask"))
                if mask.ndim != 1 or len(mask) < 2 or mask.dtype.kind != "b" or not mask[0]:
                    raise ValueError("Graph observation must permit explicit zero/continue")
                if not isinstance(observation.get("ready"), (bool, np.bool_)):
                    raise ValueError("Graph readiness must be Boolean")
                result[slot] = 0
            else:
                result[slot] = np.zeros(7)
        return result

    def _settled(self, observations, references):
        settled = True
        p = self.physics
        for slot in SLOTS:
            ref = np.asarray(p.q_ref[slot])
            if ref.shape != (7,) or not np.isfinite(ref).all() or not np.array_equal(ref, references[slot]):
                raise ValueError("Zero preparation actions changed an initial reference")
            ids = p.scene.agents[slot]
            q = np.asarray(p.scene.data.qpos[ids["qpos_ids"]])
            velocity = np.asarray(p.scene.data.qvel[ids["dof_ids"]])
            if q.shape != (7,) or velocity.shape != (7,) or not np.isfinite([q, velocity]).all():
                raise ValueError("Preparation requires finite seven-joint physical states")
            settled = settled and bool(np.max(np.abs(q-ref)) <= self.position_tolerance_rad
                and np.max(np.abs(velocity)) <= self.speed_tolerance_rad_s)
        return settled

    def _fail(self, reason, **extra):
        self._active = False
        record = dict(self.last_preparation or {})
        native_tick = int(self.physics.tick)
        known_start = "native_start_tick" in record
        charged = ((native_tick-record["native_start_tick"])*PHYSICS_DT
                   if known_start else None)
        record.update(status="failed", reason=reason,
                      native_tick=native_tick,
                      native_time_s=float(self.scene.data.time), **extra)
        record.update(charged_physical_seconds=charged,
                      charged_physical_seconds_known=known_start)
        self.last_preparation = record
        raise CommonPreparationError(record)

    def reset(self, **kwargs):
        self._active = False
        self.physics.episode_ticks = self._episode_ticks
        self.last_preparation = dict(version=VERSION, status="running", step_infos=[],
                                     preparation_interaction_must_be_charged=True)
        try:
            returned = self.env.reset(**kwargs)
            if not isinstance(returned, dict) or set(returned) != set(SLOTS):
                raise ValueError("Underlying reset must return both observations")
            start_tick, start_time = int(self.physics.tick), float(self.scene.data.time)
            if start_tick != 0 or abs(start_time) > 1e-10:
                raise ValueError("Underlying episode reset did not establish a fresh native origin")
            self.last_preparation.update(native_start_tick=start_tick,
                                         native_start_time_s=start_time)
            observations = self._read_observations()
            zeros = self._zero_actions(observations)
            references = {s: np.asarray(self.physics.q_ref[s]).copy() for s in SLOTS}
            stable_since = start_time if self._settled(observations, references) else None
            for _ in range(int(round(self.max_prepare_s/self.decision_dt))):
                before_tick, before_time = int(self.physics.tick), float(self.scene.data.time)
                _, rewards, done, info = self.env.step(zeros)
                self.last_preparation["step_infos"].append(copy.deepcopy(info))
                if not isinstance(info, dict) or info.get("status") != "ongoing" \
                        or bool(info.get("invalid", False)) or info.get("fault") or info.get("error"):
                    self._fail("preparation_terminal_or_error", original_info=info)
                if not isinstance(done, (bool, np.bool_)) or done:
                    self._fail("preparation_terminated", original_info=info)
                if not isinstance(rewards, dict) or set(rewards) != set(SLOTS) \
                        or any(isinstance(rewards[s], (bool, np.bool_))
                               or not np.isfinite(rewards[s]) or float(rewards[s]) != 0. for s in SLOTS):
                    self._fail("nonzero_or_invalid_preparation_reward", original_rewards=rewards)
                if int(self.physics.tick)-before_tick != 20 \
                        or abs(float(self.scene.data.time)-before_time-self.decision_dt) > 1e-8:
                    raise ValueError("Noncontiguous 20ms native preparation step")
                observations = self._read_observations()
                self._zero_actions(observations)
                now = float(self.scene.data.time)
                if self._settled(observations, references):
                    if stable_since is None:
                        stable_since = now
                else:
                    stable_since = None
                graph_ready = all(not isinstance(observations[s], dict) or observations[s]["ready"] for s in SLOTS)
                if stable_since is not None and now-stable_since >= self.stable_s-1e-9 and graph_ready:
                    self._origin_tick, self._origin_time = int(self.physics.tick), now
                    self.physics.episode_ticks = self._episode_ticks+self._origin_tick
                    self.last_preparation.update(status="complete", native_start_tick=start_tick,
                        native_start_time_s=start_time, prep_tick=self._origin_tick,
                        prep_time_s=self._origin_time,
                        charged_physical_seconds=(self._origin_tick-start_tick)*PHYSICS_DT,
                        charged_physical_seconds_known=True,
                        competitive_episode_ticks=self._episode_ticks,
                        native_terminal_tick=self.physics.episode_ticks)
                    self._active = True
                    return self._map_observations(self._read_observations())
            self._fail("preparation_not_settled_within_bound")
        except CommonPreparationError:
            raise
        except Exception as exc:
            self._fail("preparation_protocol_error", exception_type=type(exc).__name__, error=str(exc))

    def _map_observations(self, observations):
        if observations is None:
            return None
        if not isinstance(observations, dict) or set(observations) != set(SLOTS):
            raise ValueError("Both physical slot observations required")
        elapsed_ticks = int(self.physics.tick)-self._origin_tick
        if not 0 <= elapsed_ticks <= self._episode_ticks:
            raise ValueError("Competitive clock outside declared episode")
        remaining = 1.-elapsed_ticks/self._episode_ticks
        result = {}
        for slot in SLOTS:
            value = observations[slot]
            public = self._public(value).copy()
            public[REMAINING_INDEX] = remaining
            result[slot] = dict(value, public=public, time_s=elapsed_ticks*PHYSICS_DT) \
                if isinstance(value, dict) else public
        return result

    def observe(self, slot):
        if not self._active:
            raise RuntimeError("Successful common preparation required before policy observation")
        if slot not in SLOTS:
            raise ValueError("Unknown physical slot")
        return self._map_observations(self._read_observations())[slot]

    def step(self, actions):
        if not self._active:
            raise RuntimeError("Successful common preparation required before policy actions")
        observations, rewards, done, info = self.env.step(actions)
        if not isinstance(info, dict):
            raise ValueError("Underlying step info must be a dictionary")
        # Existing time_s, tick, entries, foul evidence and histories stay native.
        result = dict(info, native_tick=int(self.physics.tick),
                      native_time_s=float(self.scene.data.time),
                      match_tick=int(self.physics.tick)-self._origin_tick,
                      match_time_s=(int(self.physics.tick)-self._origin_tick)*PHYSICS_DT,
                      preparation_tick_offset=self._origin_tick,
                      preparation_time_offset_s=self._origin_time,
                      preparation_charged_physical_seconds=self.last_preparation["charged_physical_seconds"])
        mapped = None if observations is None else self._map_observations(self._read_observations())
        return mapped, rewards, done, result


def make_graph_env(scene, package=None, *, kind="graph", common_preparation=True,
                   preparation_kwargs=None, **kwargs):
    """Module-level serializable factory; disabled preparation preserves legacy.

    ``kind`` may be graph, mixed or a2. Pure A2 takes its existing ``config``;
    this factory does not invent a common A2 control or change its defaults.
    """
    if type(common_preparation) is not bool or kind not in ("graph", "mixed", "a2"):
        raise ValueError("Explicit preparation Boolean and supported environment kind required")
    if preparation_kwargs is not None and not isinstance(preparation_kwargs, dict):
        raise ValueError("preparation_kwargs must be a dictionary")
    if not common_preparation and preparation_kwargs:
        raise ValueError("Disabled preparation cannot accept hidden preparation parameters")
    if kind == "a2":
        if package is not None:
            raise ValueError("Pure A2 does not take a graph package")
        from .a2_env import A2Duel
        env = A2Duel(scene, **kwargs)
    else:
        from .a1_release import DEFAULT_PACKAGE
        package = DEFAULT_PACKAGE if package is None else package
        if kind == "mixed":
            from .a1_a2_duel import A1A2Duel
            env = A1A2Duel(scene, package=package, **kwargs)
        elif kwargs.get("action_subset") is not None:
            from .a1_action_subset import SubsetA1GraphEnv
            env = SubsetA1GraphEnv(scene, package=package, **kwargs)
        else:
            kwargs.pop("action_subset", None)
            if kwargs.get("attack_patch") is not None:
                from .a1_attack_patch import PatchedA1GraphEnv
                env = PatchedA1GraphEnv(scene, package=package, **kwargs)
            else:
                kwargs.pop("attack_patch", None)
                from .a1_graph_env import A1GraphEnv
                env = A1GraphEnv(scene, package=package, **kwargs)
    return CommonPreparationEnv(env, **(preparation_kwargs or {})) if common_preparation else env
