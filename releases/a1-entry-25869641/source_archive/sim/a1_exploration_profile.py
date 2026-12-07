"""Versioned global departure prior; no rewards, action names or hidden inputs.

The prior remains in every policy distribution and is not a forced timer.
Learned logits may strengthen or override it. A profile is research setup, not
evidence that a policy reacts to an opponent or performs successful fencing.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


VERSION = "a1_fixed_global_departure_prior_v1"
PROFILE_ID = "a1_global_departure_2hz_candidate_v1"
MAX_PROFILE_BYTES = 16384
_EXPECTED = dict(schema_version=1, profile_id=PROFILE_ID, status="candidate",
                 departure_hazard_per_second=2.0)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate exploration-profile key: " + key)
        result[key] = value
    return result


def _read_profile(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_PROFILE_BYTES:
        raise ValueError("Exploration profile must be a bounded regular non-symlink file")
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=_unique,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    if not isinstance(data, dict) or set(data) != set(_EXPECTED) \
            or type(data["schema_version"]) is not int or data["schema_version"] != 1 \
            or isinstance(data["departure_hazard_per_second"], bool) \
            or not isinstance(data["departure_hazard_per_second"], (int, float)) \
            or data != _EXPECTED:
        raise ValueError("Only the explicit versioned 2.0/s global-prior candidate is supported")
    return raw


@dataclass(frozen=True)
class ExplorationProfile:
    source_path: Path
    source_sha256: str

    @property
    def departure_hazard_per_second(self):
        return 2.0

    def identity(self):
        return dict(version=VERSION, profile_id=PROFILE_ID, status="candidate",
                    source_sha256=self.source_sha256,
                    departure_hazard_per_second=self.departure_hazard_per_second,
                    scope="all_currently_legal_departures_share_mass",
                    forced_switching=False, reward_or_physics_change=False)

    def validate_source(self):
        if hashlib.sha256(_read_profile(self.source_path)).hexdigest() != self.source_sha256:
            raise ValueError("Exploration-profile bytes changed after selection")
        return self


def load_exploration_profile(path):
    if isinstance(path, ExplorationProfile):
        return path.validate_source()
    path = Path(path)
    raw = _read_profile(path)
    return ExplorationProfile(path.resolve(strict=True), hashlib.sha256(raw).hexdigest())
