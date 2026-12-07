"""Explicit opt-in attribution candidate; no physics or reward changes.

This policy does not track sliding material points. It permits a continuously
observed, otherwise trustworthy forbidden geom-pair event to settle using the
existing ambiguous-cross / self-or-floor-owner conventions when first material
identity is lost. It is not enabled by importing this module or loading a file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path


_CONTRACT = {
    "schema_version": 1,
    "name": "continuous_manifold_attribution_candidate_v1",
    "status": "candidate_not_final_adopted",
    "scope": "both_physical_robot_slots",
    "changed_material_identity": "not_tracked_no_motion_blame",
    "cross_robot_convention": "ambiguous_foul_both_minus_one_no_winner",
    "self_and_floor_convention": "reliable_contact_owner_is_responsible",
    "unreliable_event_provenance": "hard_evidence_or_numerical_error",
    "material_matching_roundoff_m": 1e-9,
    "physics_force_gates_and_rewards": "unchanged",
}
_IMPLEMENTATIONS = ("contact_manifold_policy.py", "training_contacts.py", "foul_attribution.py")


@dataclass(frozen=True)
class ContactManifoldPolicy:
    """Immutable exact JSON configuration of this one candidate family."""

    source_bytes: bytes
    source_path: Path | None = None
    _implementation_sources: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.source_bytes, bytes):
            raise ValueError("Manifold policy requires immutable JSON source bytes")
        try:
            raw = json.loads(self.source_bytes)
        except (ValueError, TypeError) as exc:
            raise ValueError("Manifold policy requires exact JSON source bytes") from exc
        if (not isinstance(raw, dict) or set(raw) != set(_CONTRACT)
                or type(raw.get("schema_version")) is not int
                or type(raw.get("material_matching_roundoff_m")) not in (int, float)
                or raw != _CONTRACT):
            raise ValueError("Expected the explicit fixed manifold-attribution candidate schema")
        if self.source_path is not None:
            object.__setattr__(self, "source_path", Path(self.source_path).resolve())
        root = Path(__file__).resolve().parent
        object.__setattr__(self, "_implementation_sources", tuple(
            (name, hashlib.sha256((root/name).read_bytes()).hexdigest()) for name in _IMPLEMENTATIONS))

    @property
    def source_sha256(self):
        return hashlib.sha256(self.source_bytes).hexdigest()

    def identity(self):
        value = dict(_CONTRACT,
            policy_source_sha256=self.source_sha256,
            implementation_sha256=dict(self._implementation_sources),
            enabled_by="explicit TrainingContactMonitor manifold_policy argument only",
            exact_material_tracking_claim=False,
            final_rule_adoption=False)
        canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        value["identity_sha256"] = hashlib.sha256(canonical).hexdigest()
        return value

    def validate_source(self):
        """Recheck at reset, not every native millisecond or identity read."""
        if self.source_path is not None and self.source_path.read_bytes() != self.source_bytes:
            raise ValueError("Manifold candidate configuration changed after loading")
        root = Path(__file__).resolve().parent
        for name, digest in self._implementation_sources:
            if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest:
                raise ValueError("Manifold candidate implementation changed after loading: " + name)
        return self


def load_manifold_policy(path):
    """Load a candidate, without changing any environment or monitor."""
    path = Path(path).resolve()
    return ContactManifoldPolicy(path.read_bytes(), source_path=path).validate_source()
