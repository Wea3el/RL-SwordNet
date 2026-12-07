"""Isolated existing-action28 exit from the v7 recovery endpoint.

Only the graph action subset changes. This is not a new trajectory, automatic
exit, dynamic certificate, training admission, or old-checkpoint migration.
The original factories and their configuration files are left untouched.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .a1_action_subset import SubsetA1GraphEnv, load_action_subset
from .a1_idle_recovery_training import make_graph_env as make_idle_graph_env
from .a1_release import DEFAULT_PACKAGE
from .coordinated_idle_recovery_candidate import build_encoder as build_idle_encoder
from .timed_training import CONTACT_REVIEW_PATH


ROOT = Path(__file__).resolve().parents[1]
VERSION = "a1_existing_action28_recovery_exit_candidate_v1"
FACTORY = "sim.a1_recovery_exit_candidate:make_graph_env"
DEFAULT_PATH = ROOT / "config/a1_recovery_exit_subset_v1.json"
BASE_PATH = ROOT / "config/a1_lite_subset_v1.json"
BASE_SHA256 = "019f393efecf11a761ad85a08f864ee64b5ee54acb418993281d90dc3097aaa3"
BASE_IDS = (1, 3, 5, 7, 11, 13, 15, 16, 17, 18, 21, 24, 25, 26, 29, 30, 31, 32)
EXIT_ID = 28
EXIT_NAME = "fresh_left_high_v2f_to_upright_side_ready"
EXIT_START = "fresh_left_high_v2f"
EXIT_END = "upright_side_ready"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _owned_wrappers(env):
    """Walk real stored wrapper references, never delegated __getattr__ names.

    Mixed A1/A2 stores its real Subset under ``graph`` rather than ``env``.
    Identity de-duplication prevents its other aliases from counting twice.
    """
    pending, seen, result = [env], set(), []
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if len(seen) > 64:
            raise ValueError("Bounded explicit environment-wrapper chain required")
        result.append(item)
        try:
            fields = vars(item)
        except TypeError:
            continue
        for name in ("env", "_env", "graph", "_base"):
            child = fields.get(name)
            if child is not None:
                pending.append(child)
    return result


def _without_subset(identity):
    value = copy.deepcopy(identity)
    value.pop("action_subset", None)
    return value


def _curves(graph):
    # Catalog is the actual selected/patch-adjusted graph, not a reconstructed
    # inverse path. Its immutable hash includes every original coefficient.
    return _digest(graph.catalog)


def _unstarted(env, subset):
    physics = env.physics
    state = vars(physics)
    if float(physics.scene.data.time) != 0. or state.get("tick", 0) != 0 or "scorer" in state:
        raise ValueError("Exit subset must be installed before the first native reset")
    if subset is not None and vars(subset._env).get("executors") != {}:
        raise ValueError("Exit subset requires fresh, unstarted graph executors")


class RecoveryExitCandidateEnv:
    def __init__(self, env, package=DEFAULT_PACKAGE, *, kind="graph", graph_slot="a1",
                 subset_path=DEFAULT_PATH):
        self.env = env
        self.kind = kind
        self.graph_slots = tuple(env.graph_slots)
        expected_slots = () if kind == "a2" else ((graph_slot,) if kind == "mixed" else ("a1", "a2"))
        if self.graph_slots != expected_slots:
            raise ValueError("Declared graph slots differ from the existing v7 environment")
        self._source_bytes = Path(__file__).read_bytes()
        self._base_bytes = BASE_PATH.read_bytes()
        if _sha(self._base_bytes) != BASE_SHA256:
            raise ValueError("Exact historical Lite subset required; do not expand it implicitly")
        self._profile = load_action_subset(subset_path, package)
        self._profile_bytes = self._profile.source_bytes
        new_cfg = json.loads(self._profile_bytes)
        old_cfg = json.loads(self._base_bytes)
        expected = dict(old_cfg, name="A1 recovery exit candidate: existing Lite edges plus action 28",
                        enabled_action_ids=sorted((*BASE_IDS, EXIT_ID)))
        if new_cfg != expected:
            raise ValueError("Recovery exit candidate may enable exactly existing action28 only")
        found = [x for x in _owned_wrappers(env) if type(x) is SubsetA1GraphEnv]
        if len(found) != (1 if self.graph_slots else 0):
            raise ValueError("Exactly one real graph subset, or none for pure A2, is required")
        self._subset = found[0] if found else None
        _unstarted(env, self._subset)
        native = env.physics.scene.data
        before_state = {name: np.asarray(getattr(native, name)).copy()
                        for name in ("qpos", "qvel", "ctrl")}
        self._old_identity = copy.deepcopy(env.identity())
        self._old_without_subset = _without_subset(self._old_identity)
        self._curves_sha = None
        self._names = None
        self._node_names = None
        self._expected_allowed = None
        self._new_subset_identity = None
        self._active_nodes = None
        if self._subset is not None:
            subset = self._subset
            old = subset.action_subset.identity(subset._env.release)
            if (old["subset_sha256"] != BASE_SHA256 or tuple(old["enabled_action_ids"]) != BASE_IDS
                    or subset.action_subset.source_bytes != self._base_bytes
                    or subset._subset_identity != old):
                raise ValueError("Existing environment is not the exact original Lite subgraph")
            graph = subset._env
            self._names = tuple(graph.action_names)
            self._node_names = tuple(graph.node_names)
            if (len(self._names) != 36 or self._names[EXIT_ID] != EXIT_NAME
                    or graph.recover_action_id != 35):
                raise ValueError("Unchanged 36-selector numbering and existing action28 required")
            row = graph.catalog["actions"][EXIT_NAME]
            if (row["start_guard"], row["end_guard"], row["knot_time_s"][-1]) != (EXIT_START, EXIT_END, 2.):
                raise ValueError("Existing original action28 topology and duration required")
            self._curves_sha = _curves(graph)
            identity = self._profile.identity(graph.release)
            old_allowed = np.asarray(subset._allowed_mask, dtype=bool).copy()
            expected_old = np.zeros(36, dtype=bool)
            expected_old[[0, *BASE_IDS, 35]] = True
            if not np.array_equal(old_allowed, expected_old):
                raise ValueError("Original effective selector mask differs from its exact identity")
            allowed = old_allowed.copy()
            allowed[EXIT_ID] = True
            active_nodes = frozenset(identity["active_node_names"])
            if active_nodes != subset._active_nodes:
                raise ValueError("Action28 must not introduce or remove a graph node")
            # Commit only the subset fields used by the existing wrapper.
            subset.action_subset = self._profile
            subset._subset_identity = identity
            subset._allowed_mask = allowed
            subset._active_nodes = active_nodes
            self._expected_allowed, self._active_nodes = allowed.copy(), active_nodes
            self._new_subset_identity = copy.deepcopy(identity)
        self._validate()
        if _without_subset(env.identity()) != self._old_without_subset:
            raise AssertionError("Exit candidate changed a non-subset environment contract")
        if any(not np.array_equal(getattr(native, key), value) for key, value in before_state.items()) \
                or float(native.time) != 0.:
            raise AssertionError("Installing the exit subset changed native state")

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "env"), name)

    def _validate(self, *, curves=False):
        if Path(__file__).read_bytes() != self._source_bytes or BASE_PATH.read_bytes() != self._base_bytes:
            raise ValueError("Recovery exit implementation or historical subset changed")
        if (self._profile.source_path.read_bytes() != self._profile_bytes
                or self._profile.source_bytes != self._profile_bytes):
            raise ValueError("Recovery exit source binding changed")
        if self._subset is not None:
            s = self._subset
            if (s.action_subset is not self._profile or s._subset_identity != self._new_subset_identity
                    or not np.array_equal(s._allowed_mask, self._expected_allowed)
                    or s._active_nodes != self._active_nodes
                    or tuple(s._env.action_names) != self._names
                    or tuple(s._env.node_names) != self._node_names):
                raise ValueError("Recovery exit mask, numbering or subset binding changed")
            if curves and _curves(s._env) != self._curves_sha:
                raise ValueError("Recovery exit must preserve every original action curve")
        if curves:
            # Full package/config revalidation belongs at lifecycle boundaries,
            # not a repeated release parse on every 20ms decision.
            self._profile.validate(None if self._subset is None else self._subset._env.release)
        return self

    def identity(self):
        self._validate(curves=True)
        result = copy.deepcopy(self.env.identity())
        if _without_subset(result) != self._old_without_subset:
            raise ValueError("Recovery exit underlying non-subset identity changed")
        result.update(factory=FACTORY, recovery_exit_subset_candidate=dict(
            version=VERSION, implementation_sha256=_sha(self._source_bytes),
            subset_sha256=self._profile.source_sha256, baseline_subset_sha256=BASE_SHA256,
            enabled_additional_action_id=EXIT_ID, action_name=EXIT_NAME,
            applied_graph_slots=list(self.graph_slots), graph_mask_only=bool(self.graph_slots),
            original_action_curves_sha256=self._curves_sha,
            automatic_selection=False, native_exit_validated=False,
            old_dynamic_evidence_inherited=False, old_checkpoint_resume_allowed=False,
            formal_training_admitted=False, continuous_A2_interface_unchanged=True))
        return result

    @property
    def contract_identity(self):
        return self.identity()

    def reset(self, **kwargs):
        self._validate(curves=True)
        observations = self.env.reset(**kwargs)
        self._validate(curves=True)
        return observations

    def step(self, actions):
        self._validate()
        observations, rewards, done, info = self.env.step(actions)
        info = dict(info)
        info["recovery_exit_candidate"] = dict(version=VERSION,
            subset_sha256=self._profile.source_sha256,
            applied_graph_slots=list(self.graph_slots), automatic_selection=False,
            native_exit_validated=False)
        return observations, rewards, done, info

    def close(self):
        return self.env.close()


def make_graph_env(scene, package=DEFAULT_PACKAGE, *, episode_s=None, common_preparation=True,
                   timed_profile=CONTACT_REVIEW_PATH, kind="graph", graph_slot="a1", exact_check=False,
                   shared_limit_profile=None, subset_path=DEFAULT_PATH, **unsupported):
    env = make_idle_graph_env(scene, package=package, episode_s=episode_s,
        common_preparation=common_preparation, timed_profile=timed_profile, kind=kind,
        graph_slot=graph_slot, exact_check=exact_check,
        shared_limit_profile=shared_limit_profile, **unsupported)
    try:
        return RecoveryExitCandidateEnv(env, package, kind=kind, graph_slot=graph_slot,
                                        subset_path=subset_path)
    except BaseException:
        env.close()
        raise


make_recovery_exit_env = make_graph_env


def build_encoder(env, observations):
    if not isinstance(env, RecoveryExitCandidateEnv):
        raise ValueError("Explicit recovery exit candidate required")
    env._validate(curves=True)
    return build_idle_encoder(env.env, observations)
