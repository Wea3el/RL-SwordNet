"""Explicit, opt-in A1 active subgraph without renumbering policy outputs.

The subset removes choices, not physical checks: all original 35 action IDs and
13 node encodings remain intact.  Only declared edges are selectable, and every
active node must be connected through those exact edges.  A valid graph is not
a motion certificate or permission to run a long training job.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from .a1_attack_patch import PatchedA1GraphEnv
from .a1_graph_env import A1GraphEnv, SELECTED_RELEASE_SHA256, SLOTS
from .a1_release import DEFAULT_PACKAGE, _json, load_release


STATUS = 'candidate_not_final_adopted'
SUBSET_VERSION = 'a1_active_subgraph_v1'
MAX_SUBSET_BYTES = 16 * 1024
TOP_FIELDS = {'schema_version', 'name', 'status', 'baseline_manifest_sha256',
              'enabled_action_ids'}
REQUIRED_ATTACK_IDS = (1, 3, 5)
REQUIRED_DEFENCE_IDS = (7, 29, 30, 31, 32)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _parse(raw, release):
    if not isinstance(raw, bytes) or len(raw) > MAX_SUBSET_BYTES:
        raise ValueError('Action subset must contain bounded exact JSON bytes')
    value = _json(raw, 'A1 action subset')
    if set(value) != TOP_FIELDS or type(value['schema_version']) is not int \
            or value['schema_version'] != 1 or value['status'] != STATUS:
        raise ValueError('Exact candidate action-subset schema 1 required; unknown fields are forbidden')
    if not isinstance(value['name'], str) or not value['name'].strip() or len(value['name']) > 80:
        raise ValueError('A bounded nonempty subset name is required')
    manifest_sha = _sha(release.manifest_bytes)
    if manifest_sha != SELECTED_RELEASE_SHA256 or value['baseline_manifest_sha256'] != manifest_sha:
        raise ValueError('Action subset must bind the exact selected baseline manifest')
    ids = value['enabled_action_ids']
    if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids) \
            or ids != sorted(set(ids)) or any(not 0 < i < len(release.action_names) for i in ids):
        raise ValueError('Unique ascending nonzero in-range action IDs required; wait ID 0 is implicit')
    if not set(REQUIRED_ATTACK_IDS + REQUIRED_DEFENCE_IDS).issubset(ids):
        raise ValueError('Three attack families and left/right/high defence families are required')
    base = release.new_executor()
    names = tuple(release.action_names[i] for i in ids)
    active = {node for name in names for node in
              (base.actions[name].start_node, base.actions[name].end_node)}
    if base.node not in active:
        raise ValueError('The original common initial node must remain active')
    adjacency = {node: set() for node in active}
    reverse = {node: set() for node in active}
    for name in names:
        edge = base.actions[name]
        adjacency[edge.start_node].add(edge.end_node)
        reverse[edge.end_node].add(edge.start_node)

    def reachable(graph):
        visited, pending = set(), [base.node]
        while pending:
            node = pending.pop()
            if node not in visited:
                visited.add(node)
                pending.extend(graph[node] - visited)
        return visited

    if reachable(adjacency) != active or reachable(reverse) != active:
        raise ValueError('Active graph must be strongly connected using declared edges; no hidden bridges')
    ordered_nodes = tuple(node for node in base.nodes if node in active)
    return value, tuple(ids), names, ordered_nodes


@dataclass(frozen=True)
class ActionSubset:
    source_bytes: bytes
    package_dir: Path
    source_path: Path | None = None

    @property
    def source_sha256(self):
        return _sha(self.source_bytes)

    def _release(self, release=None):
        return load_release(self.package_dir) if release is None else release

    def validate(self, release=None):
        if self.source_path is not None and self.source_path.read_bytes() != self.source_bytes:
            raise ValueError('Action subset source changed after loading')
        release = self._release(release)
        release._assert_current()
        _parse(self.source_bytes, release)
        return self

    def identity(self, release=None):
        release = self._release(release)
        self.validate(release)
        value, ids, names, nodes = _parse(self.source_bytes, release)
        full_nodes = release.new_executor().nodes
        return dict(version=SUBSET_VERSION, name=value['name'], status=STATUS,
                    admitted_to_training=False, subset_sha256=self.source_sha256,
                    baseline_manifest_sha256=_sha(release.manifest_bytes),
                    enabled_action_ids=list(ids), enabled_action_names=list(names),
                    effective_action_ids=[0, *ids], active_node_names=list(nodes),
                    action_output_count=len(release.action_names), full_node_count=len(full_nodes),
                    effective_action_count=1 + len(ids), active_node_count=len(nodes),
                    mask_contract='original 35 IDs; original 13 node encodings; base mask AND declared edges; wait 0 always allowed',
                    implementation_sha256=_sha(Path(__file__).read_bytes()),
                    preserved='exact underlying curves, node coordinates, native stepping, observations except mask, rewards and referee',
                    certification='subset connectivity binds inputs only; inherited motion proofs are not subset or long-run admission')


def load_action_subset(path, package=DEFAULT_PACKAGE):
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size > MAX_SUBSET_BYTES:
        raise ValueError('Expected a bounded action-subset JSON file')
    return ActionSubset(path.read_bytes(), Path(package).resolve(), path).validate()


class SubsetA1GraphEnv:
    """Restrict the existing graph adapter, never add a motion or remap an ID."""

    def __init__(self, scene_dir, *, action_subset, attack_patch=None, package=DEFAULT_PACKAGE,
                 episode_s=30., exact_check=False, contact_profile=None, mechanical_stop_policy=None,
                 recovery_profile=None):
        subset = (action_subset if isinstance(action_subset, ActionSubset)
                  else load_action_subset(action_subset, package))
        subset.validate()
        common = dict(package=package, episode_s=episode_s, exact_check=exact_check,
                      contact_profile=contact_profile, recovery_profile=recovery_profile)
        if mechanical_stop_policy is not None:
            common['mechanical_stop_policy'] = mechanical_stop_policy
        self._env = (A1GraphEnv(scene_dir, **common) if attack_patch is None else
                     PatchedA1GraphEnv(scene_dir, attack_patch=attack_patch, **common))
        self.action_subset = subset
        self._subset_identity = subset.identity(self._env.release)
        self._allowed_mask = np.zeros(self._env.action_count, dtype=bool)
        self._allowed_mask[self._subset_identity['effective_action_ids']] = True
        if self._env.recover_action_id is not None:
            self._allowed_mask[self._env.recover_action_id] = True
        self._active_nodes = frozenset(self._subset_identity['active_node_names'])
        if attack_patch is not None:
            changed = self._env.attack_patch.identity(self._env.release)['changed_actions']
            if any(row['action_id'] not in self._subset_identity['enabled_action_ids']
                   for row in changed.values()):
                raise ValueError('Motion patch may only change enabled subset actions')

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_env'), name)

    @property
    def contract_identity(self):
        result = self._env.identity()
        subset = copy.deepcopy(self._subset_identity)
        if self._env.recover_action_id is not None:
            subset.update(baseline_action_output_count=subset['action_output_count'],
                          action_output_count=self._env.action_count,
                          effective_action_ids=[*subset['effective_action_ids'], self._env.recover_action_id],
                          effective_action_count=subset['effective_action_count'] + 1,
                          mask_contract='original subset IDs preserved; appended explicit recovery only when physically eligible')
        result.update(action_subset=subset,
                      baseline_action_release_certifies_subset=False)
        return result

    def identity(self):
        return self.contract_identity

    def action_mask(self, slot):
        return np.asarray(self._env.action_mask(slot), dtype=bool) & self._allowed_mask

    def _observations(self, observations):
        if observations is None:
            return None
        return {slot: dict(value, mask=np.asarray(value['mask'], dtype=bool) & self._allowed_mask)
                for slot, value in observations.items()}

    def observe(self, slot):
        value = self._env.observe(slot)
        return dict(value, mask=np.asarray(value['mask'], dtype=bool) & self._allowed_mask)

    def reset(self, goal=None, initial_nodes=None):
        # Re-read exact source bytes before any native reset or state mutation.
        if self.action_subset.identity(self._env.release) != self._subset_identity:
            raise ValueError('Action subset identity changed during candidate use')
        if initial_nodes is not None:
            if not isinstance(initial_nodes, dict) or set(initial_nodes) != set(SLOTS):
                raise ValueError('initial_nodes must explicitly name exactly a1 and a2')
            if any(not isinstance(node, str) or node not in self._active_nodes
                   for node in initial_nodes.values()):
                raise ValueError('Reset initial nodes must belong to the active subset')
        return self._observations(self._env.reset(goal=goal, initial_nodes=initial_nodes))

    def step(self, actions):
        if self._env.physics.done:
            raise RuntimeError('reset() required')
        if not isinstance(actions, dict) or set(actions) != set(SLOTS):
            raise ValueError('Provide one integer action for each slot')
        # Validate the entire request without stepping, observing or requesting
        # either executor, so a bad second slot cannot start the first slot.
        for slot, action in actions.items():
            if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) \
                    or not 0 <= action < self._env.action_count:
                raise ValueError('Discrete action must be an in-range integer')
            if not self.action_mask(slot)[action]:
                raise ValueError(f'Unavailable {slot} subset action: no queue, bridge or interrupt is allowed')
        observations, rewards, done, info = self._env.step(actions)
        return self._observations(observations), rewards, done, info
