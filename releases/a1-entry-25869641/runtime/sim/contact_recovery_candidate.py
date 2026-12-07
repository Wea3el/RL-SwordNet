"""Opt-in local research candidate: shared contact evidence + explicit A1 exit.

Not a replacement for the authorized v1 training factory or a long-run permit.
The original 10 ms contact parameters, physical limits, 60 s referee and 83
shared physical observations are retained. Only A1 gets its own finite-skill
recovery selector; continuous A2 keeps the existing seven-vector interface.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .a1_common_preparation import CommonPreparationEnv
from .a1_recovery import DEFAULT_PATH as RECOVERY_PATH
from .a1_release import DEFAULT_PACKAGE
from .interaction_candidate_env import make_interaction_candidate_env


ROOT = Path(__file__).resolve().parents[1]
VERSION = "shared_sampled_contact_explicit_a1_recovery_candidate_v2"
VALIDITY_PATH = ROOT / "config/sampled_weapon_validity_candidate_v2.json"


class _Policies:
    """One shared validity definition, not a skill-dependent referee."""
    version = VERSION
    research_training_authorized = False

    def __init__(self, previous, validity):
        self.previous, self.validity = previous, validity
        self.manifold, self.events = previous.manifold, previous.events
        self._source = Path(__file__).read_bytes()

    def identity(self):
        value = self.previous.identity()
        value.update(version=VERSION, validity=self.validity.identity(),
            implementation_sha256=hashlib.sha256(self._source).hexdigest(),
            admitted_to_training=False, admitted_to_formal_comparison=False,
            research_training_authorized=False,
            scope="local sampled-contact and explicit-recovery candidate; not an interval collision certificate")
        return value

    def validate_source(self):
        if Path(__file__).read_bytes() != self._source:
            raise ValueError("Contact/recovery candidate implementation changed")
        self.previous.validate_source()
        self.validity.validate_source()


def make_candidate_env(scene, package=DEFAULT_PACKAGE, *, kind="graph", graph_slot="a1",
                       common_preparation=True, recovery_profile=RECOVERY_PATH,
                       validity_path=VALIDITY_PATH):
    """Graph/graph, mixed in either slot, or continuous/continuous; opt-in only.

    Candidate status stays false for training admission even if a bounded
    native demonstration succeeds. Scoring and reward definitions are reused,
    not rewritten to favor recovery or turn an invalid round into a win.
    """
    from .sampled_weapon_validity_candidate import load_sampled_weapon_validity
    if kind not in ("graph", "mixed", "a2") or type(common_preparation) is not bool:
        raise ValueError("Explicit supported candidate kind and preparation switch required")
    validity = load_sampled_weapon_validity(validity_path)
    candidate = make_interaction_candidate_env(scene, package, kind=kind,
        graph_slot=graph_slot, common_preparation=False,
        recovery_profile=None if kind == "a2" else recovery_profile)
    if candidate.physics.interaction_candidate is not candidate.policies:
        raise ValueError("Candidate policies changed before installation")
    policies = _Policies(candidate.policies, validity)
    candidate.policies = policies
    candidate.physics.interaction_candidate = policies
    return CommonPreparationEnv(candidate) if common_preparation else candidate
