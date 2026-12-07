"""Deduplicate settled physical-component contacts across tessellation gaps.

This is an event ledger, not contact attribution. Raw first-contact evidence
remains untouched. Only a pair which has actually produced an attributed foul
point is eligible; new pairs and uncharged ambiguous contacts remain visible.
"""
from __future__ import annotations

from numbers import Integral
import re

from .foul_attribution import FORBIDDEN_CONTACTS


VERSION = "settled_physical_component_pair_until_20ms_geometric_release_v2"


def canonical_pair(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(x, bool) or not isinstance(x, Integral) or x < 0 for x in value)
            or value[0] >= value[1]):
        raise ValueError("Explicit sorted distinct nonnegative geom IDs required")
    return (int(value[0]), int(value[1]))


def canonical_component_pair(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("Explicit two-component contact identity required")
    result=[]
    roles={'blade','handle','guard','arm_link','base','adapter_plate','clamp_bridge','handle_collar','floor'}
    for part in value:
        if (not isinstance(part,(list,tuple)) or len(part)!=3 or part[0] not in {'a1','a2','world'}
                or part[1] not in roles or isinstance(part[2],bool)
                or not isinstance(part[2],Integral) or part[2]<0
                or (part[1]=='floor' and not (part[0]=='world' and part[2]==0))
                or (part[1]!='floor' and (part[0]=='world' or part[2]==0))):
            raise ValueError("Component requires exact owner, semantic role and native rigid body ID")
        result.append((part[0],part[1],int(part[2])))
    if result[0]>=result[1]:
        raise ValueError("Component pair must be canonically sorted and distinct")
    return tuple(result)


def component_catalog(model):
    """Bind collidable native geometry IDs to explicit named model components.

    Names are authoritative model metadata, never parsed from a contact ID.
    Native body ownership is independently checked. Unknown collidable model
    parts fail closed rather than being grouped into a whole-robot catch-all.
    """
    import mujoco
    catalog={}
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,geom)
        body=int(model.geom_bodyid[geom])
        body_name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,body)
        if name=='floor' and body==0:
            catalog[geom]=('world','floor',0)
            continue
        if not isinstance(name,str) or not name.startswith(('a1_','a2_')):
            raise ValueError("Unknown collidable geometry owner")
        owner,suffix=name[:2],name[3:]
        if not isinstance(body_name,str) or not body_name.startswith(owner+'_'):
            raise ValueError("Geometry namespace contradicts native body owner")
        required_body=None
        if re.fullmatch(r'shinai_blade_collision_\d+',suffix):
            role,required_body='blade',owner+'_shinai'
        elif re.fullmatch(r'shinai_handle_collision_\d+',suffix):
            role,required_body='handle',owner+'_shinai'
        elif suffix=='shinai_guard_collision':
            role,required_body='guard',owner+'_shinai'
        elif re.fullmatch(r'arm_proxy_[0-6]',suffix):
            role='arm_link'
        elif suffix=='base_collision' or re.fullmatch(r'base_post_collision_\d+',suffix):
            role,required_body='base',owner+'_fixed_base'
        elif suffix in {'adapter_plate_collision','clamp_bridge_collision'}:
            role=suffix.removesuffix('_collision');required_body=owner+'_sword_fixture'
        elif re.fullmatch(r'handle_collar_collision_\d+_\d+',suffix):
            role,required_body='handle_collar',owner+'_grip_clamp'
        else:
            raise ValueError("Unclassified collidable geometry: "+name)
        if required_body is not None and body_name!=required_body:
            raise ValueError("Named semantic component is attached to an unexpected native rigid body")
        catalog[geom]=(owner,role,body)
    for owner in ('a1','a2'):
        owned=[part for part in catalog.values() if part[0]==owner]
        if not {'blade','handle','guard','arm_link'}.issubset({x[1] for x in owned}):
            raise ValueError("Incomplete robot physical-component catalog")
    return catalog


def component_pair_for_geoms(geom_pair,catalog):
    pair=canonical_pair(geom_pair)
    if any(geom not in catalog for geom in pair):
        raise ValueError("Contact geometry absent from bound native component catalog")
    return canonical_component_pair(sorted(catalog[geom] for geom in pair))


class SettledContactLedger:
    """A native-clock ledger, independent from manifold IDs and blame samples."""

    def __init__(self, tick, *, release_dwell_ticks=20):
        if (type(tick) is not int or tick < 0
                or type(release_dwell_ticks) is not int or release_dwell_ticks != 20):
            raise ValueError("Exact native origin and approved 20ms release dwell required")
        self.last_tick = tick
        self.release_dwell_ticks = release_dwell_ticks
        self._settled = {}  # physical-component pair -> first geometrically absent tick
        self._active = set()
        self._suppressed_ids = set()

    def begin_tick(self, tick, *, geometric_active_pairs, verdicts):
        if type(tick) is not int or tick != self.last_tick + 1:
            raise ValueError("Settled contact ledger requires contiguous native ticks")
        if not isinstance(geometric_active_pairs, (list, tuple)):
            raise ValueError("Explicit complete geometric contact pair list required")
        pairs = [canonical_component_pair(x) for x in geometric_active_pairs]
        if len(pairs) != len(set(pairs)):
            raise ValueError("Geometric contact pair list must be deduplicated")
        active = set(pairs)
        if not isinstance(verdicts, (list, tuple)):
            raise ValueError("Complete contact verdict list required")
        evidence_pairs = {}
        for item in verdicts:
            if not isinstance(item, dict) or item.get("category") not in FORBIDDEN_CONTACTS:
                raise ValueError("Only explicitly forbidden pair verdicts reach this ledger")
            canonical_pair(item.get("geom_pair"))
            pair = canonical_component_pair(item.get("component_pair"))
            contact_id = item.get("contact_id")
            if not isinstance(contact_id, str) or not contact_id:
                raise ValueError("Explicit contact ID and geom-pair provenance required")
            if pair not in active:
                raise ValueError("Qualifying foul pair absent from geometric contact evidence")
            if contact_id in evidence_pairs and evidence_pairs[contact_id] != pair:
                raise ValueError("One contact ID cannot change geometry identity")
            evidence_pairs[contact_id] = pair
        # Expire before considering a returning contact: a return at exactly
        # first_absent + 20 ticks is a new event, not an endless grace period.
        for pair, absent_since in list(self._settled.items()):
            if absent_since is not None and tick - absent_since >= self.release_dwell_ticks:
                del self._settled[pair]
            elif pair in active:
                self._settled[pair] = None
            elif absent_since is None:
                self._settled[pair] = tick
        self.last_tick = tick
        self._active = active
        self._suppressed_ids = {identity for identity, pair in evidence_pairs.items()
                                if pair in self._settled}
        return set(self._suppressed_ids)

    def mark_scored(self, verdicts):
        for item in verdicts:
            if item.get("status") not in ("single_foul", "double_foul"):
                raise ValueError("An uncharged or ambiguous pair cannot become settled")
            pair = canonical_component_pair(item.get("component_pair"))
            if pair not in self._active:
                raise ValueError("Only a currently evidenced pair can become settled")
            self._settled[pair] = None

    def diagnostics(self):
        return dict(version=VERSION, release_dwell_ticks=self.release_dwell_ticks,
            geometric_active_component_pairs=[[list(c) for c in pair] for pair in sorted(self._active)],
            settled_component_pairs=[dict(component_pair=[list(c) for c in pair], absent_since_tick=start)
                           for pair, start in sorted(self._settled.items())],
            suppressed_contact_ids=sorted(self._suppressed_ids))
