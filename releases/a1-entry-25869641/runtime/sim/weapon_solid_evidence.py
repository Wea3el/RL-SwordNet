"""Read-only evidence for the compiled finite-cylinder weapon solids.

This is NOT a contact-validity guard, a compliance calibration, or an interval
collision certificate. In particular, sampled native poses do not describe all
RK4 substages. No result here admits a transition, changes a reward, or changes
physics. A weapon is the UNION of its compiled cylinders, not independent caps.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import mujoco
import numpy as np


VERSION = "compiled_weapon_solid_evidence_v1_shadow"


def _vector(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("Finite three-vector required")
    return value


def _unit(value):
    value = _vector(value)
    length = float(np.linalg.norm(value))
    if abs(length-1.) > 1e-10:
        raise ValueError("Unit direction required")
    return value


@dataclass(frozen=True)
class NativeCylinder:
    """One unmodified native cylinder; its local +Z is its world axis."""
    name: str
    geom_id: int
    center: np.ndarray
    axis: np.ndarray
    radius: float
    half_length: float

    def __post_init__(self):
        center, axis = _vector(self.center).copy(), _unit(self.axis).copy()
        if (not np.isfinite([self.radius, self.half_length]).all()
                or self.radius <= 0 or self.half_length <= 0):
            raise ValueError("Positive finite cylinder dimensions required")
        center.flags.writeable = axis.flags.writeable = False
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "axis", axis)


def cylinders_from_native(model, data, slot, *, include_guard=True):
    """Copy actual geom dimensions and current native world transforms only."""
    if slot not in ("a1", "a2") or type(include_guard) is not bool:
        raise ValueError("Explicit physical slot and Boolean guard switch required")
    result = []
    for gid in range(model.ngeom):
        name = model.geom(gid).name or ""
        if not (name.startswith(slot+"_shinai_blade_collision_") or
                include_guard and name == slot+"_shinai_guard_collision"):
            continue
        if model.geom_type[gid] != int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            raise ValueError("Weapon evidence supports compiled finite cylinders only")
        result.append(NativeCylinder(name, gid, data.geom_xpos[gid],
            data.geom_xmat[gid].reshape(3, 3)[:, 2],
            float(model.geom_size[gid, 0]), float(model.geom_size[gid, 1])))
    if not result:
        raise ValueError("No native weapon cylinders found")
    return tuple(result)


def roundoff_slack(*values):
    """Floating-point evaluation slack, NOT a physical penetration allowance."""
    scale = max((float(np.max(np.abs(value))) for value in values), default=1.)
    return 128*np.finfo(float).eps*max(1., scale)


def finite_cylinder_signed_distance(point, cylinder):
    """Exact analytic point SDF of ONE closed, flat-ended cylinder."""
    delta = _vector(point)-cylinder.center
    axial = float(delta@cylinder.axis)
    radial = float(np.linalg.norm(delta-axial*cylinder.axis))
    offsets = np.array([radial-cylinder.radius, abs(axial)-cylinder.half_length])
    return float(np.linalg.norm(np.maximum(offsets, 0.))+min(float(max(offsets)), 0.))


def _line_interval(point, direction, cylinder):
    """Closed parameter interval in an infinite line lying in one cylinder.

    Long-double quadratic evaluation and stable roots avoid a near-parallel
    determinant cutoff. No small nonzero radial direction is treated as zero.
    """
    p = np.asarray(_vector(point)-cylinder.center, dtype=np.longdouble)
    v = np.asarray(_vector(direction), dtype=np.longdouble)
    axis = np.asarray(cylinder.axis, dtype=np.longdouble)
    z, vz = p@axis, v@axis
    radial, vr = p-z*axis, v-vz*axis
    a, b = vr@vr, radial@vr
    c = radial@radial-np.longdouble(cylinder.radius)**2
    lo, hi = np.longdouble(-np.inf), np.longdouble(np.inf)
    if a == 0:
        if c > 0:
            return None
    else:
        disc = b*b-a*c
        if disc < 0:
            return None
        root = np.sqrt(disc)
        q = -b-np.copysign(root, b)
        roots = (-b/a, -b/a) if q == 0 else (q/a, c/q)
        lo, hi = min(roots), max(roots)
    h = np.longdouble(cylinder.half_length)
    if vz == 0:
        if abs(z) > h:
            return None
    else:
        ends = ((-h-z)/vz, (h-z)/vz)
        lo, hi = max(lo, min(ends)), min(hi, max(ends))
    return (float(lo), float(hi)) if lo <= hi else None


def segment_union_intrusions(start, end, cylinders):
    """Where a finite axis segment is strictly inside the OTHER full solid.

    A positive result is a structural core-in-solid witness, not a measure of
    overlap volume. A negative result alone never proves no contact/crossing.
    Boundary/tangent contact is reported separately from strict intrusion.
    """
    start, end = _vector(start), _vector(end)
    direction = end-start
    if not np.linalg.norm(direction) > 0:
        raise ValueError("Nonzero finite segment required")
    intrusion, boundary = [], []
    for cylinder in cylinders:
        interval = _line_interval(start, direction, cylinder)
        if interval is None:
            continue
        low, high = max(0., interval[0]), min(1., interval[1])
        if low > high:
            continue
        middle = start+.5*(low+high)*direction
        clearance = finite_cylinder_signed_distance(middle, cylinder)
        slack = roundoff_slack(start, end, cylinder.center, cylinder.radius, cylinder.half_length)
        row = dict(geom_id=cylinder.geom_id, name=cylinder.name,
            parameter_interval=[low, high], midpoint_signed_distance_m=clearance)
        (intrusion if clearance < -slack else boundary).append(row)
    return dict(strict_core_intrusion=bool(intrusion), intrusions=intrusion,
        boundary_or_roundoff_ambiguous=boundary,
        scope="current finite segment versus cylinder union; not swept solid or RK4 certificate")


def witness_surface_exposure(point, outward_normal, cylinders, *, owner_geom_id=None):
    """Is the native surface witness exterior in its claimed outward direction?

    Analytic ray occupancy catches shared internal end caps even when neither
    primitive individually contains the point strictly in its interior.
    Off-surface or inconsistent witnesses are UNKNOWN, never repaired/snapped.
    """
    point, normal = _vector(point), _unit(outward_normal)
    cylinders = tuple(cylinders)
    if not cylinders:
        raise ValueError("Nonempty weapon solid required")
    distances = [finite_cylinder_signed_distance(point, c) for c in cylinders]
    slack = roundoff_slack(point, *[c.center for c in cylinders])
    interior = [c.geom_id for c, distance in zip(cylinders, distances) if distance < -slack]
    if interior:
        return dict(status="interior_to_union", exposed=False, interior_geom_ids=interior)
    surface = [c for c, d in zip(cylinders, distances) if abs(d) <= slack]
    if not surface:
        return dict(status="unknown_off_native_surface", exposed=None,
            nearest_primitive_signed_distance_m=min(distances))
    owners = [c for c in surface if owner_geom_id is None or c.geom_id == owner_geom_id]
    supported = []
    for c in owners:
        z = float(normal@c.axis)
        support = c.radius*np.linalg.norm(normal-z*c.axis)+c.half_length*abs(z)
        gap = float(support-(point-c.center)@normal)
        if abs(gap) <= slack:
            supported.append(c.geom_id)
    if not supported:
        return dict(status="unknown_normal_not_surface_support", exposed=None)
    covered = []
    for c in cylinders:
        interval = _line_interval(point, normal, c)
        if interval is not None and interval[0] <= slack and interval[1] > slack:
            covered.append(c.geom_id)
    if covered:
        return dict(status="hidden_or_inward_union_surface", exposed=False,
            covering_outward_ray_geom_ids=covered, supporting_geom_ids=supported)
    return dict(status="exposed_union_surface", exposed=True, supporting_geom_ids=supported)


def aggregate_normal_reaction(contacts, separating_normal):
    """Vector reaction ON a2 from all a1/a2 blade contacts, in world coordinates.

    Each row supplies geom names, native geom1-to-geom2 unit normal, and its
    finite nonnegative normal force. The caller must justify the supplied
    a1-to-a2 separating normal; its provenance is not inferred from force.
    """
    separating_normal = _unit(separating_normal)
    resultant, scalar_sum = np.zeros(3), 0.
    for row in contacts:
        first, second = row["geoms"]
        owners = tuple(name.split("_", 1)[0] for name in (first, second))
        if set(owners) != {"a1", "a2"} or not all("_shinai_blade_collision_" in n for n in (first, second)):
            raise ValueError("Only cross blade-blade native contacts accepted")
        force = float(row["normal_force_n"])
        if not np.isfinite(force) or force < 0:
            raise ValueError("Finite nonnegative native normal reaction required")
        normal = _unit(row["normal"])
        resultant += force*normal*(1. if owners[0] == "a1" else -1.)
        scalar_sum += force
    projection = float(resultant@separating_normal)
    return dict(normal_force_scalar_sum_n=scalar_sum,
        resultant_on_a2_world_n=resultant.tolist(), resultant_norm_n=float(np.linalg.norm(resultant)),
        separating_projection_n=projection,
        positive_separating_reaction=bool(projection > roundoff_slack(resultant, scalar_sum)),
        excludes_tangential_friction=True, scope="current native manifold, not impulse/energy or causal blame")


def _blade_axis(cylinders):
    blade = [c for c in cylinders if "_shinai_blade_collision_" in c.name]
    if not blade:
        raise ValueError("Explicit native blade cylinders required")
    center, axis = blade[0].center, blade[0].axis
    bounds = []
    slack = roundoff_slack(*[c.center for c in blade])
    for c in blade:
        relative = c.center-center
        z = float(relative@axis)
        if np.linalg.norm(c.axis-axis) > 1e-10 or np.linalg.norm(relative-z*axis) > slack:
            raise ValueError("Compiled blade pieces must share one native rigid axis")
        bounds.append((z-c.half_length, z+c.half_length))
    bounds.sort()
    far = bounds[0][1]
    for low, high in bounds[1:]:
        if low > far+slack:
            raise ValueError("Compiled blade has an axial gap")
        far = max(far, high)
    return center+bounds[0][0]*axis, center+far*axis


def _closest_axis_direction(first, second):
    """A direction for force projection, NOT a separation certificate."""
    a, b = first
    c, d = second
    u, v, delta = b-a, d-c, c-a
    pairs = []
    for point, other, edge in ((a, c, v), (b, c, v)):
        pairs.append((point, other+np.clip((point-other)@edge/(edge@edge), 0., 1.)*edge))
    for point, other, edge in ((c, a, u), (d, a, u)):
        pairs.append((other+np.clip((point-other)@edge/(edge@edge), 0., 1.)*edge, point))
    solution = np.linalg.lstsq(np.column_stack((u, -v)), delta, rcond=None)[0]
    if np.all(solution >= 0.) and np.all(solution <= 1.):
        pairs.append((a+solution[0]*u, c+solution[1]*v))
    p, q = min(pairs, key=lambda pair: float(np.linalg.norm(pair[1]-pair[0])))
    difference, length = q-p, float(np.linalg.norm(q-p))
    return (None if length <= roundoff_slack(p, q) else difference/length), length


def inspect_weapon_pair(cylinders_by_slot, contacts):
    """Detached current-frame shadow summary; never a valid/admitted result.

    Contact rows use snapshot's ``geoms, normal, point_m, depth_m,
    normal_force_n``. ``depth_m`` must be nonnegative. Geometry may include the
    guard for core exclusion/exterior-union checks; reactions are blade only.
    """
    if set(cylinders_by_slot) != {"a1", "a2"}:
        raise ValueError("Both physical-slot solids required")
    solids = {slot: tuple(value) for slot, value in cylinders_by_slot.items()}
    axes = {slot: _blade_axis(value) for slot, value in solids.items()}
    core = {slot: segment_union_intrusions(*axes[slot], solids["a2" if slot == "a1" else "a1"])
            for slot in ("a1", "a2")}
    direction, axis_distance = _closest_axis_direction(axes["a1"], axes["a2"])
    all_contacts, exposed_contacts, witnesses = [], [], []
    ids = {c.name: c for solid in solids.values() for c in solid}
    for contact in contacts:
        names = contact["geoms"]
        if not all("_shinai_blade_collision_" in name for name in names):
            continue
        if len(names) != 2 or names[0][:2] == names[1][:2]:
            raise ValueError("Cross-robot blade pair required")
        normal, point = _unit(contact["normal"]), _vector(contact["point_m"])
        depth = float(contact["depth_m"])
        if not np.isfinite(depth) or depth < 0:
            raise ValueError("Nonnegative finite contact depth required")
        surfaces = []
        for name, sign in zip(names, (1., -1.)):
            c = ids[name]
            witness = point+.5*depth*sign*normal
            surfaces.append(witness_surface_exposure(witness, sign*normal,
                solids[name[:2]], owner_geom_id=c.geom_id))
        trusted = all(item["exposed"] is True for item in surfaces)
        row = dict(geoms=list(names), depth_m=depth, normal_force_n=float(contact["normal_force_n"]),
            both_witnesses_exposed=trusted, surfaces=surfaces)
        witnesses.append(row)
        all_contacts.append(contact)
        if trusted:
            exposed_contacts.append(contact)
    raw_reaction = aggregate_normal_reaction(all_contacts, direction) if direction is not None else None
    exposed_reaction = aggregate_normal_reaction(exposed_contacts, direction) if direction is not None else None
    geometry = {slot: [dict(name=c.name, geom_id=c.geom_id, center=c.center.tolist(),
        axis=c.axis.tolist(), radius=c.radius, half_length=c.half_length) for c in solid]
        for slot, solid in solids.items()}
    geometry_bytes = json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode()
    return dict(version=VERSION, shadow_only=True, transition_admitted=False,
        native_geometry_transform_sha256=hashlib.sha256(geometry_bytes).hexdigest(),
        native_cylinder_count={slot: len(solid) for slot, solid in solids.items()},
        core_intrusion={slot: True if result["strict_core_intrusion"] else
            None if result["boundary_or_roundoff_ambiguous"] else False for slot, result in core.items()},
        core_details=core, sampled_axis_distance_m=axis_distance,
        separating_direction_a1_to_a2=None if direction is None else direction.tolist(),
        direction_scope="sampled closest finite axes only; no swept/native-RK4 separation proof",
        all_blade_normal_reaction=raw_reaction, exposed_blade_normal_reaction=exposed_reaction,
        blade_contacts=witnesses,
        limitations=["rigid cylinder proxy, not measured shinai material compliance",
            "current native pose only, not the complete RK4 interval",
            "no core intrusion and positive force do not alone certify acceptable contact",
            "off-surface witnesses remain unknown; no projection/snapping"])


def inspect_native_weapon_pair(scene):
    """Read actual compiled transforms and native forces without mj_step/forward."""
    model, data = scene.model, scene.data
    solids = {slot: cylinders_from_native(model, data, slot, include_guard=True) for slot in ("a1", "a2")}
    contacts, force = [], np.zeros(6)
    for index in range(data.ncon):
        c = data.contact[index]
        names = [model.geom(int(g)).name or "" for g in (c.geom1, c.geom2)]
        if not all("_shinai_blade_collision_" in name for name in names) or names[0][:2] == names[1][:2]:
            continue
        mujoco.mj_contactForce(model, data, index, force)
        contacts.append(dict(geoms=names, point_m=c.pos.tolist(), normal=c.frame[:3].tolist(),
            depth_m=max(0., -float(c.dist)), normal_force_n=float(force[0])))
    return inspect_weapon_pair(solids, contacts)
