"""Opt-in descriptor-to-worker bridge; not training admission or a scheduler.

The existing worker's ``factory`` extension accepts the returned opponent and
setup dictionaries unchanged. The central caller binds the complete catalog,
descriptor, bridge source and opponent identity before collection. A worker
independently reloads/checks those bindings, then uses the catalog's already
bound controller (including compound cycles), never the legacy three-edge
``reference_attack`` rebinder. No policy, reward, physics or old default changes.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .a1_complete_opportunities import OpportunityCatalog, load_opportunities
from .a1_reward_contract import INTERACTION_CONTRACT_VERSION


VERSION = "a1_complete_opportunity_worker_bridge_v1_candidate"
OPPONENT_FACTORY = "sim.a1_complete_opportunity_jobs:make_worker_opponent"
SETUP_FACTORY = "sim.a1_complete_opportunity_jobs:make_worker_setup"
_SPEC_FIELDS = {"learner_slot", "opponent", "setup_spec", "reset_kwargs", "evidence_base",
                "strict_reward_contract", "reward_contract_version"}


def _source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _plain_copy(value):
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Finite bounded JSON worker assignment required") from exc
    if len(raw.encode()) > 65536:
        raise ValueError("Bounded worker assignment required")
    return json.loads(raw)


def _digest(value):
    # All bridge identities are plain JSON, exactly matching the existing
    # worker's canonical digest (no tensors, paths or custom coercions).
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _load_assignment(*, catalog_path, expected_catalog_identity, descriptor,
                     expected_bridge_sha256):
    if not isinstance(catalog_path, str) or not Path(catalog_path).is_absolute():
        raise ValueError("Explicit absolute opportunity catalog path required")
    if expected_bridge_sha256 != _source_sha256():
        raise ValueError("Opportunity bridge source differs from central assignment")
    catalog = load_opportunities(catalog_path)
    expected = _plain_copy(expected_catalog_identity)
    if not isinstance(expected, dict) or catalog.identity() != expected:
        raise ValueError("Opportunity catalog identity differs from central assignment")
    assigned = _plain_copy(descriptor)
    if not isinstance(assigned, dict) or not isinstance(assigned.get("id"), str):
        raise ValueError("Explicit complete opportunity descriptor required")
    exact = catalog.get_descriptor(assigned["id"], assigned.get("learner_slot"))
    if assigned != exact:
        raise ValueError("Opportunity descriptor differs from central assignment")
    if assigned["admitted_to_training"] is not False or assigned["native_evidence_status"] != "pending":
        raise ValueError("This bridge cannot fabricate course admission")
    return catalog, exact


class _BoundOpportunityOpponent:
    def __init__(self, catalog, descriptor, reference, bridge_sha256):
        self.catalog, self.descriptor, self.reference = catalog, copy.deepcopy(descriptor), reference
        self.catalog_identity = catalog.identity()
        self.bridge_sha256 = bridge_sha256

    def _validate(self):
        if _source_sha256() != self.bridge_sha256 or self.catalog.identity() != self.catalog_identity:
            raise ValueError("Opportunity implementation/catalog changed during collection")

    def act(self, observation, **kwargs):
        # The underlying controller sees its OWN state only, just as before.
        # The existing worker checks the immutable opponent identity before
        # and after collect_round. Do not reread/hash source files on every
        # 20ms action: that is unnecessary filesystem work and introduces a
        # new per-step operational fault surface. The already bound in-memory
        # controller is the exact centrally assigned job throughout the round.
        return self.reference.act(observation, **kwargs)

    def identity(self):
        self._validate()
        identity = self.reference.identity()
        # Preserve reference_attack/reference for the old explicit left/right
        # teacher prelude's fresh-reference checks. Counters never enter this
        # identity, so the worker can compare it after an entire round.
        identity["opportunity_bridge"] = dict(version=VERSION,
            implementation_sha256=self.bridge_sha256,
            catalog_identity=copy.deepcopy(self.catalog_identity),
            descriptor=copy.deepcopy(self.descriptor), admitted_to_training=False)
        return identity

    def diagnostics(self):
        self._validate()
        result = self.reference.diagnostics()
        result["opportunity_id"] = self.descriptor["id"]
        return result


def make_worker_opponent(*, env, catalog_path, expected_catalog_identity,
                         descriptor, expected_bridge_sha256):
    """Importable existing-worker factory; no native step, reset or learner use."""
    catalog, exact = _load_assignment(catalog_path=catalog_path,
        expected_catalog_identity=expected_catalog_identity, descriptor=descriptor,
        expected_bridge_sha256=expected_bridge_sha256)
    reference = catalog.make_opponent(exact["id"], env)
    return _BoundOpportunityOpponent(catalog, exact, reference, expected_bridge_sha256)


def make_worker_setup(*, catalog_path, expected_catalog_identity,
                      descriptor, expected_bridge_sha256):
    """Importable teacher-only setup; never manufacture common-start setup."""
    catalog, exact = _load_assignment(catalog_path=catalog_path,
        expected_catalog_identity=expected_catalog_identity, descriptor=descriptor,
        expected_bridge_sha256=expected_bridge_sha256)
    if exact["start_type"] != "teacher_prepared":
        raise ValueError("Common-initial opportunities must have setup_spec=None")
    legacy_hook = catalog.make_learner_setup(exact["id"])
    if not callable(legacy_hook):
        raise ValueError("Explicit existing teacher prelude hook required")

    def setup(**kwargs):
        # This prefix alone is intentionally teacher-directed and excluded
        # from PPO by the original hook. It consumes the original 60s clock.
        if kwargs.get("learner_slot") != exact["learner_slot"]:
            raise ValueError("Teacher setup learner slot differs from central descriptor")
        current, _ = _load_assignment(catalog_path=catalog_path,
            expected_catalog_identity=expected_catalog_identity, descriptor=exact,
            expected_bridge_sha256=expected_bridge_sha256)
        current.bind_environment(kwargs["env"])
        identity = kwargs["opponent"].identity()
        bridge = identity.get("opportunity_bridge", {})
        if bridge.get("descriptor") != exact or bridge.get("catalog_identity") != expected_catalog_identity \
                or bridge.get("implementation_sha256") != expected_bridge_sha256:
            raise ValueError("Teacher setup and assigned opponent identities differ")
        return legacy_hook(**kwargs)
    return setup


def build_worker_specs(catalog, opportunity_id, learner_slot, env):
    """Return seven directly accepted ``RoundJob`` kwargs, without launching it.

    The caller still owns weights, four RNG streams, indices, deadlines and
    worker environment/source identity. This function is neither their
    checkpoint validator nor a readiness receipt. All course admission stays
    false even though a bounded diagnostic job can be represented and checked.
    """
    if not isinstance(catalog, OpportunityCatalog):
        raise ValueError("Validated OpportunityCatalog required")
    descriptor = catalog.get_descriptor(opportunity_id, learner_slot)
    kwargs = dict(catalog_path=str(catalog.source_path), expected_catalog_identity=catalog.identity(),
                  descriptor=descriptor, expected_bridge_sha256=_source_sha256())
    opponent = make_worker_opponent(env=env, **kwargs)
    return dict(learner_slot=learner_slot,
                opponent=dict(kind="factory", factory=OPPONENT_FACTORY,
                    kwargs=copy.deepcopy(kwargs), identity_sha256=_digest(opponent.identity())),
                setup_spec=(dict(factory=SETUP_FACTORY, kwargs=copy.deepcopy(kwargs))
                            if descriptor["start_type"] == "teacher_prepared" else None),
                reset_kwargs={}, evidence_base=dict(opportunity_bridge=dict(version=VERSION,
                    descriptor=copy.deepcopy(descriptor), admitted_to_training=False,
                    status="worker_assignment_only_pending_native_and_training_admission")),
                strict_reward_contract=True, reward_contract_version=INTERACTION_CONTRACT_VERSION)


def validate_worker_specs(specs, env):
    """Independently reject altered descriptors, identities, setup or rewards."""
    candidate = _plain_copy(specs)
    if not isinstance(candidate, dict) or set(candidate) != _SPEC_FIELDS:
        raise ValueError("Exact seven opportunity RoundJob fields required")
    opponent = candidate.get("opponent")
    if not isinstance(opponent, dict) or set(opponent) != {"kind", "factory", "kwargs", "identity_sha256"} \
            or opponent["kind"] != "factory" or opponent["factory"] != OPPONENT_FACTORY \
            or not isinstance(opponent["kwargs"], dict):
        raise ValueError("Explicit opportunity factory opponent required")
    catalog, descriptor = _load_assignment(**opponent["kwargs"])
    if candidate["learner_slot"] != descriptor["learner_slot"]:
        raise ValueError("Round learner slot differs from assigned opportunity descriptor")
    expected = build_worker_specs(catalog, descriptor["id"], descriptor["learner_slot"], env)
    if candidate != expected:
        raise ValueError("Opportunity worker specs differ from central exact assignment")
    return dict(status="validated_worker_assignment_not_course_admission",
                admitted_to_training=False, native_steps_performed=0,
                opponent_identity_sha256=opponent["identity_sha256"])
