"""Batched, differentiable MPM in metres, seconds and pascals.

The simulator receives particles, their material, and a scene: gravity,
frame intervals, an optional support plane and moving rigid bodies. It has no notion
of datasets, grippers or hands. The constitutive law is EMPM's fixed-corotated elasticity.

The transfers are APIC in the moving least squares form of Hu et al. (2018): stress and velocity gradient go
through the weights, not through their slopes as in EMPM. With slopes, a node that hardly belongs to a stretched
particle still gets much force from it and can reach any speed.

Each quantity is written once per substep, because Warp keeps stale adjoints for
overwritten array elements. Long rollouts are differentiated by replaying one
short segment at a time from states stored at the frame boundaries.
"""

from __future__ import annotations

from typing import Any
from dataclasses import dataclass
import math

import torch
import warp as wp

from . import meeting
from .equilibrium import balancing_stress
from .meeting import BOND_GRIDS, COPIES, MEET_SUBSTEPS, Meeting, Still, bonded_pairs, constant
from .reuse import Reuse, fingerprints


@dataclass
class Scene:
    """What acts on the object: B scenes, T frames, G convex parts of rigid bodies.

    A part is the places x with ``normal . x <= offset`` for all K of its planes in its own frame. What touches
    a part moves with it, whether it is pushed, pinched or carried, as far as the material bears the pull.
    The support stops what falls on it and holds it back by Coulomb friction.
    """

    intervals_s: torch.Tensor  # (B, T-1)
    gravity: torch.Tensor  # (B, 3)
    plane_point: torch.Tensor  # (B, 3)
    plane_normal: torch.Tensor  # (B, 3); zero when the scene has no support
    body_rotation: torch.Tensor  # (B, T, G, 3, 3), from its own frame to the world
    body_position: torch.Tensor  # (B, T, G, 3)
    body_planes: torch.Tensor  # (B, G, K, 4), outward unit normal and offset; (0, 0, 0, -1) marks an unused body
    plane_friction: torch.Tensor  # (B,)

    KEYS = ("intervals_s", "gravity", "plane_point", "plane_normal", "plane_friction",
            "body_rotation", "body_position", "body_planes")

    def __post_init__(self):
        scenes, frames, bodies, _ = self.body_position.shape
        expected = {
            "intervals_s": (scenes, frames - 1), "gravity": (scenes, 3), "plane_point": (scenes, 3), "plane_normal": (scenes, 3),
            "plane_friction": (scenes,), "body_rotation": (scenes, frames, bodies, 3, 3), "body_position": (scenes, frames, bodies, 3),
            "body_planes": (scenes, bodies, self.body_planes.shape[2], 4),
        }
        for name, shape in expected.items():
            if tuple(getattr(self, name).shape) != shape:
                raise ValueError(f"Scene {name} must have shape {shape}, got {tuple(getattr(self, name).shape)}")
        if (self.plane_friction < 0).any():
            raise ValueError("Friction must not be negative")
        if not (self.intervals_s > 0).all():
            raise ValueError("Frame intervals must be positive")


@dataclass(frozen=True)
class SceneMPMConfig:
    dx: float = 0.005
    density: float = 2000.0
    cfl: float = 0.3
    substeps_per_frame: int | None = None  # overrides the CFL choice
    margin_m: float = 0.08
    particle_volume_m3: float = 0.0025**3  # of a particle whose relative volume is 1; turns stress into motion
    segment_substeps: int = 32
    max_grid_nodes: int = 20_000_000
    start_in_equilibrium: bool = False  # the first frame already carries its weight
    total_lagrangian: bool = False  # particles keep the grid nodes of the first frame (reference_mpm.py)
    measured_step: bool = False  # with total_lagrangian, a step as long as the shape of each frame allows, instead of cfl
    self_contact: bool = True  # with total_lagrangian, parts of the object that meet push each other; the moving grid does so by itself
    body_contact: str = "follow"  # what touches a body moves with it, or "push": it is only pushed out and held by friction
    body_friction: float = 1.0  # of the bodies, with "push"
    bond_opening_m: float = 0.001  # by which a bond between two objects opens while it loses its strength
    max_objects: int = 20  # that one scene may have, when ``simulate`` is told which particle belongs to which object

    def __post_init__(self):
        if min(self.dx, self.density, self.cfl, self.margin_m) <= 0:
            raise ValueError("MPM scales must be positive")
        if self.bond_opening_m <= 0:
            raise ValueError("A bond needs some way to open")
        if self.max_objects < 1:
            raise ValueError("A scene needs room for at least one object")
        if self.segment_substeps < 1:
            raise ValueError("A segment needs at least one substep")
        if self.body_contact not in {"follow", "push"} or self.body_friction < 0:
            raise ValueError("body_contact must be 'follow' or 'push', and its friction not negative")
        if self.body_contact == "push" and not self.total_lagrangian:
            raise ValueError("body_contact 'push' needs total_lagrangian")


WINDOW_STEP = 8  # the window of the grid around the object grows by so many nodes, so that few sizes occur
TEAM = 32  # GPU threads that run together, and add up their particles before one of them writes to the grid
NOWHERE = wp.constant(1 << 30)  # node of a thread without a particle
GRAPH_SUBSTEPS = 16  # substeps sent to the GPU at once; even, so that they end in the state they started from
TOUCH_M = 0.0005  # what lies this near to the surface of a body, or inside it, touches it
SHEAR = 0.57735  # shear stress at which a material flows, over its yield stress when pulled
ELASTIC = 1.0e20  # a yield stress no material reaches


@wp.func
def skew_vector(m: wp.mat33):
    return wp.vec3(m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1])


@wp.func
def rotation_by_svd(F: wp.mat33):
    U = wp.mat33()
    V = wp.mat33()
    sigma = wp.vec3()
    wp.svd3(F, U, sigma, V)
    return U * wp.transpose(V)


@wp.func
def broken_down(F: wp.mat33):
    """Crushed flat, turned inside out, or zero: the rotation is hardly defined, and its slope has to be held."""
    size = wp.ddot(F, F)
    return wp.determinant(F) <= 1.0e-3 * size * wp.sqrt(size)


@wp.func
def closest_rotation(F: wp.mat33):
    """Rotation part of F by Newton's iteration, right to single precision. Warp's SVD is off by 1e-3 at 20% strain."""
    if broken_down(F):
        return rotation_by_svd(F)
    R = F
    for _ in range(12):
        other = wp.transpose(wp.inverse(R))
        scale = wp.sqrt(wp.sqrt(wp.ddot(other, other) / wp.ddot(R, R)))
        following = 0.5 * (scale * R + (1.0 / scale) * other)
        change = following - R
        R = following
        if wp.ddot(change, change) < 1.0e-12:
            break
    return R


@wp.func_grad(closest_rotation)
def adj_closest_rotation(F: wp.mat33, adj_ret: wp.mat33):
    # The SVD adjoint divides by differences of singular values, which are zero at
    # rest. The rotation itself only needs their pairwise sums, the eigenvalues of trace(S) - S.
    R = closest_rotation(F)
    if not broken_down(F):
        S = wp.transpose(R) * F
        S = 0.5 * (S + wp.transpose(S))
        sums = wp.identity(n=3, dtype=float) * wp.trace(S) - S
        wp.adjoint[F] += R * wp.skew(wp.inverse(sums) * skew_vector(wp.transpose(R) * adj_ret))
        return
    U = wp.mat33()
    V = wp.mat33()
    sigma = wp.vec3()
    wp.svd3(F, U, sigma, V)
    w = wp.transpose(V) * skew_vector(wp.transpose(R) * adj_ret)
    y = V * wp.vec3(
        w[0] / wp.max(sigma[1] + sigma[2], 1.0e-3),
        w[1] / wp.max(sigma[0] + sigma[2], 1.0e-3),
        w[2] / wp.max(sigma[0] + sigma[1], 1.0e-3))
    wp.adjoint[F] += R * wp.skew(y)


@wp.func
def spline(fx: wp.vec3):
    a = wp.vec3(1.5) - fx
    b = fx - wp.vec3(1.0)
    c = fx - wp.vec3(0.5)
    return wp.matrix_from_rows(0.5 * wp.cw_mul(a, a), wp.vec3(0.75) - wp.cw_mul(b, b), 0.5 * wp.cw_mul(c, c))


@wp.func
def base_node(x: wp.vec3, inv_dx: float):
    return wp.vec3i(int(x[0] * inv_dx - 0.5), int(x[1] * inv_dx - 0.5), int(x[2] * inv_dx - 0.5))


@wp.func
def bearable(stress: wp.mat33, mu: float):
    """Initial stress, limited to a quarter of the shear stiffness. Beyond that a shape cannot hold itself up."""
    size = wp.sqrt(wp.ddot(stress, stress))
    limit = 0.25 * 2.0 * mu
    if size <= limit:
        return stress
    return stress * (limit / size)


@wp.func
def yielded(strained: wp.mat33, turn: wp.mat33, mu: float, yield_stress: float, viscosity: float, step: float):
    """Von Mises plasticity: stress beyond the yield stress makes the material flow, at constant volume.

    ``turn`` is the rotation of ``strained`` and ``yield_stress`` the stress at which a pulled bar starts to flow.
    ``viscosity`` (shear, Pa s) resists the flow; without it all stress beyond the yield stress is gone at once.
    """
    stretch = wp.transpose(turn) * strained
    mean = wp.trace(stretch) / 3.0
    shape = stretch - wp.identity(n=3, dtype=float) * mean
    size = wp.sqrt(wp.ddot(shape, shape) + 1.0e-20)  # not zero, where the slope of the root has no end
    limit = 0.8164966 * yield_stress / (2.0 * mu) * mean  # sqrt(2/3)
    if size <= limit:
        return strained
    flow = (1.0 - limit / size) / (1.0 + viscosity / (mu * step))
    kept = wp.identity(n=3, dtype=float) * mean + shape * (1.0 - flow)
    ratio = wp.max(wp.determinant(stretch), 1.0e-6) / wp.max(wp.determinant(kept), 1.0e-6)
    return (turn * kept) * wp.pow(ratio, 1.0 / 3.0)


@wp.struct
class Bodies:
    """Convex parts of rigid bodies over one frame interval: pose at its start, linear and angular velocity."""

    position: wp.array2d(dtype=wp.vec3)
    rotation: wp.array2d(dtype=wp.mat33)
    linear: wp.array2d(dtype=wp.vec3)
    angular: wp.array2d(dtype=wp.vec3)
    planes: wp.array3d(dtype=wp.vec4)
    reach: wp.array2d(dtype=float)  # nothing farther from ``position`` than this touches the part
    name: wp.array(dtype=int)  # which part of the scene it is; that stays when others come near
    count: int


BODY_ARRAYS = ("position", "rotation", "linear", "angular", "planes", "reach", "name")


@wp.func
def internal_stress(f: wp.mat33, turn: wp.mat33, initial: wp.mat33, mu: float, lam: float):
    """Kirchhoff stress of the deformation ``f`` with the rotation ``turn``, on top of what the first frame carries."""
    J = wp.determinant(f)
    tau = 2.0 * mu * (f - turn) * wp.transpose(f) + wp.identity(n=3, dtype=float) * (lam * J * (J - 1.0))
    return 0.5 * (tau + wp.transpose(tau)) + f * bearable(initial, mu) * wp.transpose(f)


@wp.func
def fits(base: wp.vec3i, x_nodes: int, y_nodes: int, z_nodes: int):
    """Whether the 27 nodes from ``base`` on lie in the window of the grid."""
    return base[0] >= 0 and base[1] >= 0 and base[2] >= 0 and base[0] + 3 <= x_nodes and base[1] + 3 <= y_nodes and base[2] + 3 <= z_nodes


@wp.kernel
def particles_to_grid(
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), C: wp.array2d(dtype=wp.mat33), F: wp.array2d(dtype=wp.mat33),
    active: wp.array2d(dtype=int), volume: wp.array2d(dtype=float), initial: wp.array2d(dtype=wp.mat33), mu: wp.array2d(dtype=float), lam: wp.array2d(dtype=float),
    step: wp.array(dtype=float), density: wp.array2d(dtype=float), dx: float, corner: wp.array(dtype=wp.vec3i), lost: wp.array(dtype=int),
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float),
):
    b, p = wp.tid()
    if active[b, p] == 0 or volume[b, p] == 0.0:
        return
    inv_dx = 1.0 / dx
    place = base_node(x[b, p], inv_dx)
    base = place - corner[b]
    if not fits(base, mass.shape[1], mass.shape[2], mass.shape[3]):
        lost[0] = 1
        return
    tau = internal_stress(F[b, p], closest_rotation(F[b, p]), initial[b, p], mu[b, p], lam[b, p])
    fx = x[b, p] * inv_dx - wp.vec3(float(place[0]), float(place[1]), float(place[2]))
    w = spline(fx)
    # Only volumes relative to each other matter: they scale mass and stress alike.
    share = volume[b, p]
    turn = C[b, p] - tau * (4.0 * inv_dx * inv_dx * step[b] / density[b, p])  # the stress acts like one more velocity gradient
    for i in range(3):
        for j in range(3):
            for k in range(3):
                offset = (wp.vec3(float(i), float(j), float(k)) - fx) * dx
                weight = share * w[i, 0] * w[j, 1] * w[k, 2]
                wp.atomic_add(momentum, b, base[0] + i, base[1] + j, base[2] + k,
                              weight * density[b, p] * (v[b, p] + turn * offset))
                wp.atomic_add(mass, b, base[0] + i, base[1] + j, base[2] + k, weight * density[b, p])


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    for (int far = 16; far > 0; far >>= 1)
        for (int a = 0; a < 3; ++a) {
            const int other = __shfl_xor_sync(0xffffffffu, value[a], far);
            value[a] = other < value[a] ? other : value[a];
        }
#endif
    return value;
""")
def lowest_of_team(value: wp.vec3i) -> wp.vec3i:
    """Smallest value in each direction among 32 threads that run together. All of them have to call it."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    for (int far = 16; far > 0; far >>= 1)
        for (int a = 0; a < 4; ++a) value[a] += __shfl_xor_sync(0xffffffffu, value[a], far);
#endif
    return value;
""")
def sum_of_team(value: wp.vec4) -> wp.vec4:
    """Sum over 32 threads that run together. All of them have to call it."""
    ...


@wp.kernel(enable_backward=False)
def teams_to_grid(
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), C: wp.array2d(dtype=wp.mat33), F: wp.array2d(dtype=wp.mat33),
    active: wp.array2d(dtype=int), volume: wp.array2d(dtype=float), initial: wp.array2d(dtype=wp.mat33), mu: wp.array2d(dtype=float), lam: wp.array2d(dtype=float),
    step: wp.array(dtype=float), density: wp.array2d(dtype=float), dx: float, corner: wp.array(dtype=wp.vec3i), lost: wp.array(dtype=int),
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float),
):
    """``particles_to_grid`` for teams of 32 threads, whose neighbouring particles share most nodes.

    Nearly all the time of the plain kernel goes into threads that wait to add to the same node. Here each thread
    works out its own particle once, the team adds up node by node among itself, and one of them writes the sum.
    What lies too far from the rest of its team goes to the grid directly.
    """
    b, team, lane = wp.tid()
    p = team * TEAM + lane
    inv_dx = 1.0 / dx
    here = p < x.shape[1]
    if here:
        here = active[b, p] != 0
    base = wp.vec3i(NOWHERE, NOWHERE, NOWHERE)
    push = wp.mat33(0.0)
    fx = wp.vec3(0.0)
    share = float(0.0)
    place = wp.vec3i(0, 0, 0)
    if here:
        place = base_node(x[b, p], inv_dx)
        here = fits(place - corner[b], mass.shape[1], mass.shape[2], mass.shape[3])
        if not here:
            lost[0] = 1
    if here:
        base = place - corner[b]
        share = volume[b, p]
        push = internal_stress(F[b, p], closest_rotation(F[b, p]), initial[b, p], mu[b, p], lam[b, p]) * (4.0 * inv_dx * inv_dx * step[b] / density[b, p])
        fx = x[b, p] * inv_dx - wp.vec3(float(place[0]), float(place[1]), float(place[2]))
    w = spline(fx)
    low = lowest_of_team(base)
    first = base - low
    near = here and first[0] <= 3 and first[1] <= 3 and first[2] <= 3
    most = wp.vec3i(0, 0, 0)
    if near:
        most = wp.vec3i(-first[0], -first[1], -first[2])
    most = lowest_of_team(most)
    velocity = wp.vec3(0.0)
    turn = wp.mat33(0.0)
    if here:
        velocity = v[b, p]
        turn = C[b, p] - push
    heavy = float(0.0)
    if here:
        heavy = share * density[b, p]
    if low[0] < NOWHERE:
        for i in range(3 - most[0]):
            for j in range(3 - most[1]):
                for k in range(3 - most[2]):
                    a = i - first[0]
                    c = j - first[1]
                    d = k - first[2]
                    add = wp.vec4(0.0, 0.0, 0.0, 0.0)
                    if near and a >= 0 and a < 3 and c >= 0 and c < 3 and d >= 0 and d < 3:
                        weight = heavy * w[a, 0] * w[c, 1] * w[d, 2]
                        value = weight * (velocity + turn * ((wp.vec3(float(a), float(c), float(d)) - fx) * dx))
                        add = wp.vec4(value[0], value[1], value[2], weight)
                    total = sum_of_team(add)
                    if lane == 0 and total[3] > 0.0:
                        wp.atomic_add(momentum, b, low[0] + i, low[1] + j, low[2] + k, wp.vec3(total[0], total[1], total[2]))
                        wp.atomic_add(mass, b, low[0] + i, low[1] + j, low[2] + k, total[3])
    if here and not near:
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    weight = heavy * w[i, 0] * w[j, 1] * w[k, 2]
                    wp.atomic_add(momentum, b, base[0] + i, base[1] + j, base[2] + k,
                                  weight * (velocity + turn * ((wp.vec3(float(i), float(j), float(k)) - fx) * dx)))
                    wp.atomic_add(mass, b, base[0] + i, base[1] + j, base[2] + k, weight)


@wp.func
def contact_velocity(v: wp.vec3, n: wp.vec3, friction: float):
    """Contact with the support: stop approach along n, then apply Coulomb friction. Separation is free."""
    vn = wp.dot(v, n)
    if vn >= 0.0:
        return v
    tangent = v - vn * n
    speed = wp.length(tangent)
    limit = -friction * vn
    if speed <= limit:
        return wp.vec3(0.0)
    return tangent * (1.0 - limit / speed)


@wp.func
def turned(axis: wp.vec3, v: wp.vec3):
    """``v`` rotated about ``axis`` by its length in radians."""
    angle = wp.length(axis)
    n = axis / wp.max(angle, 1.0e-12)
    return v * wp.cos(angle) + wp.cross(n, v) * wp.sin(angle) + n * (wp.dot(n, v) * (1.0 - wp.cos(angle)))


@wp.func
def distance_to(s: Bodies, b: int, q: int, at: wp.vec3, t: float, enough: float):
    """Distance of ``at`` from the surface of part q, negative inside; or some value from ``enough`` on, if it is that far.

    Hands have parts with dozens of planes. One plane is often all it takes to know that a part does not matter.
    """
    local = wp.transpose(s.rotation[b, q]) * turned(-t * s.angular[b, q], at - s.position[b, q] - t * s.linear[b, q])
    distance = float(-1.0e9)
    for k in range(s.planes.shape[2]):
        plane = s.planes[b, q, k]
        distance = wp.max(distance, wp.dot(wp.vec3(plane[0], plane[1], plane[2]), local) - plane[3])
        if distance >= enough:
            return distance
    return distance


@wp.func
def body_velocity(s: Bodies, b: int, q: int, at: wp.vec3, t: float):
    return s.linear[b, q] + wp.cross(s.angular[b, q], at - s.position[b, q] - t * s.linear[b, q])


@wp.func
def touches_any(s: Bodies, b: int, at: wp.vec3, now: float, near: float):
    """Whether a place is in a body or as ``near`` as this to its surface."""
    for q in range(s.count):
        if wp.length(at - s.position[b, q] - now * s.linear[b, q]) < s.reach[b, q] + near and distance_to(s, b, q, at, now, near) < near:
            return True
    return False


@wp.kernel
def tick(clock: wp.array(dtype=int), substeps: int):
    clock[0] = clock[0] + substeps


@wp.kernel
def wait_when_done(
    before: wp.array2d(dtype=Any), moved: wp.array2d(dtype=Any), needs: wp.array(dtype=int), substep: int, clock: wp.array(dtype=int),
    after: wp.array2d(dtype=Any),
):
    """Scenes that have done the substeps they need for this frame stay as they are until the others are done too."""
    b, p = wp.tid()
    if clock[0] + substep < needs[b]:
        after[b, p] = moved[b, p]
    else:
        after[b, p] = before[b, p]


for _kind in (wp.vec3, wp.mat33, wp.vec4, wp.float32):  # known before anything is recorded
    wp.overload(wait_when_done, [wp.array2d(dtype=_kind), wp.array2d(dtype=_kind), wp.array(dtype=int), int, wp.array(dtype=int), wp.array2d(dtype=_kind)])


@wp.kernel
def mark_touched(
    x: wp.array2d(dtype=wp.vec3), active: wp.array2d(dtype=int), s: Bodies, step: wp.array(dtype=float), substep: int, clock: wp.array(dtype=int), dx: float,
    volume: wp.array2d(dtype=float), density: wp.array2d(dtype=float), yield_stress: wp.array2d(dtype=float), corner: wp.array(dtype=wp.vec3i),
    touched: wp.array4d(dtype=wp.vec2),
):
    """Mass that touches a body, on every node that moves it, and the sum of that mass times its yield stress."""
    b, p = wp.tid()
    if active[b, p] == 0 or volume[b, p] == 0.0:
        return
    if not touches_any(s, b, x[b, p], float(clock[0] + substep) * step[b], TOUCH_M):
        return
    place = base_node(x[b, p], 1.0 / dx)
    base = place - corner[b]
    if not fits(base, touched.shape[1], touched.shape[2], touched.shape[3]):
        return
    w = spline(x[b, p] / dx - wp.vec3(float(place[0]), float(place[1]), float(place[2])))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                weight = volume[b, p] * density[b, p] * w[i, 0] * w[j, 1] * w[k, 2]
                wp.atomic_add(touched, b, base[0] + i, base[1] + j, base[2] + k, wp.vec2(weight, weight * yield_stress[b, p]))


@wp.func
def nearest_part(s: Bodies, b: int, at: wp.vec3, t: float):
    """The part whose surface is nearest to ``at``, or that it lies deepest in."""
    found = int(0)
    nearest = float(1.0e9)
    for q in range(s.count):
        distance = distance_to(s, b, q, at, t, nearest)
        if distance < nearest:
            nearest = distance
            found = q
    return found


@wp.func_grad(nearest_part)
def adj_nearest_part(s: Bodies, b: int, at: wp.vec3, t: float, adj_ret: int):
    pass  # which part it is does not vary smoothly


@wp.func
def normal_of(s: Bodies, b: int, q: int, at: wp.vec3, t: float):
    """Outward normal of part q at its face nearest to ``at``."""
    local = wp.transpose(s.rotation[b, q]) * turned(-t * s.angular[b, q], at - s.position[b, q] - t * s.linear[b, q])
    normal = wp.vec3(0.0)
    distance = float(-1.0e9)
    for k in range(s.planes.shape[2]):
        plane = s.planes[b, q, k]
        n = wp.vec3(plane[0], plane[1], plane[2])
        beyond = wp.dot(n, local) - plane[3]
        if beyond > distance:
            distance = beyond
            normal = n
    return turned(t * s.angular[b, q], s.rotation[b, q] * normal)


@wp.func_grad(normal_of)
def adj_normal_of(s: Bodies, b: int, q: int, at: wp.vec3, t: float, adj_ret: wp.vec3):
    pass  # the motion of the bodies is given


@wp.func
def pulled(free: wp.vec3, body: wp.vec3, n: wp.vec3, mass: float, share: float, yield_stress: float, viscosity: float, dx: float, step: float):
    """Velocity of a node next to a body that moves with ``body`` there.

    The body stops what comes towards it. It pulls the rest along with no more than the material bears: its
    yield stress and its viscous resistance to flow, over a cell face, in the ``share`` of the node's mass that
    touches the body. What never yields follows entirely. What flows shears next to the skin instead.
    """
    slip = free - body
    slip = slip - wp.min(wp.dot(slip, n), 0.0) * n
    speed = wp.sqrt(wp.dot(slip, slip) + 1.0e-16)
    area = dx * dx * share
    left = wp.max(mass * speed - step * area * SHEAR * yield_stress, 0.0) / (mass + step * area * viscosity / dx)
    return body + slip * (left / speed)


@wp.kernel
def update_grid(
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float),
    gravity: wp.array(dtype=wp.vec3), plane_point: wp.array(dtype=wp.vec3), plane_normal: wp.array(dtype=wp.vec3),
    s: Bodies, step: wp.array(dtype=float), substep: int, clock: wp.array(dtype=int), dx: float, heaviest: wp.array(dtype=float),
    plane_friction: wp.array(dtype=float), touched: wp.array4d(dtype=wp.vec2),
    viscosity: wp.array(dtype=float), particle_volume: float, corner: wp.array(dtype=wp.vec3i),
    velocity: wp.array4d(dtype=wp.vec3),
):
    b, i, j, k = wp.tid()
    m = mass[b, i, j, k]
    if m <= 1.0e-12 * heaviest[b]:
        velocity[b, i, j, k] = wp.vec3(0.0)
        return
    node = wp.vec3(float(corner[b][0] + i), float(corner[b][1] + j), float(corner[b][2] + k)) * dx
    free = momentum[b, i, j, k] / m + step[b] * gravity[b]
    holding = touched[b, i, j, k]
    if holding[0] > 0.0:
        now = float(clock[0] + substep) * step[b]
        q = nearest_part(s, b, node, now)
        velocity[b, i, j, k] = pulled(
            free, body_velocity(s, b, q, node, now), normal_of(s, b, q, node, now), m * particle_volume, holding[0] / m,
            holding[1] / holding[0], viscosity[b], dx, step[b])
        return
    if wp.length_sq(plane_normal[b]) > 0.5 and wp.dot(node - plane_point[b], plane_normal[b]) <= 0.0:
        velocity[b, i, j, k] = contact_velocity(free, plane_normal[b], plane_friction[b])
    else:
        velocity[b, i, j, k] = free

@wp.kernel
def grid_to_particles(
    x: wp.array2d(dtype=wp.vec3), F: wp.array2d(dtype=wp.mat33), active: wp.array2d(dtype=int),
    velocity: wp.array4d(dtype=wp.vec3), step: wp.array(dtype=float), mu: wp.array2d(dtype=float), yield_stress: wp.array2d(dtype=float), viscosity: wp.array(dtype=float), dx: float, upper: wp.vec3, corner: wp.array(dtype=wp.vec3i),
    x_out: wp.array2d(dtype=wp.vec3), v_out: wp.array2d(dtype=wp.vec3),
    C_out: wp.array2d(dtype=wp.mat33), F_out: wp.array2d(dtype=wp.mat33),
):
    b, p = wp.tid()
    if active[b, p] == 0:
        x_out[b, p] = x[b, p]
        F_out[b, p] = F[b, p]
        return
    inv_dx = 1.0 / dx
    place = base_node(x[b, p], inv_dx)
    base = place - corner[b]
    if not fits(base, velocity.shape[1], velocity.shape[2], velocity.shape[3]):
        x_out[b, p] = x[b, p]
        F_out[b, p] = F[b, p]
        return
    fx = x[b, p] * inv_dx - wp.vec3(float(place[0]), float(place[1]), float(place[2]))
    w = spline(fx)
    new_v = wp.vec3(0.0)
    new_C = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                weight = w[i, 0] * w[j, 1] * w[k, 2]
                g = velocity[b, base[0] + i, base[1] + j, base[2] + k]
                new_v = new_v + weight * g
                new_C = new_C + wp.outer(g, wp.vec3(float(i), float(j), float(k)) - fx) * (4.0 * inv_dx * weight)
    moved = x[b, p] + step[b] * new_v
    x_out[b, p] = wp.vec3(
        wp.clamp(moved[0], 2.0 * dx, upper[0]), wp.clamp(moved[1], 2.0 * dx, upper[1]), wp.clamp(moved[2], 2.0 * dx, upper[2]))
    v_out[b, p] = new_v
    C_out[b, p] = new_C
    stretched = (wp.identity(n=3, dtype=float) + step[b] * new_C) * F[b, p]
    if yield_stress[b, p] < ELASTIC:
        F_out[b, p] = yielded(stretched, closest_rotation(stretched), mu[b, p], yield_stress[b, p], viscosity[b], step[b])
    else:
        F_out[b, p] = stretched


# ``grid_to_particles`` in two parts, for the way back only. Together they do the same.


@wp.kernel
def gather_velocity(
    x: wp.array2d(dtype=wp.vec3), active: wp.array2d(dtype=int), velocity: wp.array4d(dtype=wp.vec3), dx: float, corner: wp.array(dtype=wp.vec3i),
    v_out: wp.array2d(dtype=wp.vec3), C_out: wp.array2d(dtype=wp.mat33),
):
    b, p = wp.tid()
    if active[b, p] == 0:
        return
    inv_dx = 1.0 / dx
    place = base_node(x[b, p], inv_dx)
    base = place - corner[b]
    if not fits(base, velocity.shape[1], velocity.shape[2], velocity.shape[3]):
        return
    fx = x[b, p] * inv_dx - wp.vec3(float(place[0]), float(place[1]), float(place[2]))
    w = spline(fx)
    new_v = wp.vec3(0.0)
    new_C = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                weight = w[i, 0] * w[j, 1] * w[k, 2]
                g = velocity[b, base[0] + i, base[1] + j, base[2] + k]
                new_v = new_v + weight * g
                new_C = new_C + wp.outer(g, wp.vec3(float(i), float(j), float(k)) - fx) * (4.0 * inv_dx * weight)
    v_out[b, p] = new_v
    C_out[b, p] = new_C


@wp.kernel
def move_particles(
    x: wp.array2d(dtype=wp.vec3), F: wp.array2d(dtype=wp.mat33), active: wp.array2d(dtype=int),
    v: wp.array2d(dtype=wp.vec3), C: wp.array2d(dtype=wp.mat33), window: wp.vec3i,
    step: wp.array(dtype=float), mu: wp.array2d(dtype=float), yield_stress: wp.array2d(dtype=float), viscosity: wp.array(dtype=float), dx: float, upper: wp.vec3, corner: wp.array(dtype=wp.vec3i),
    x_out: wp.array2d(dtype=wp.vec3), F_out: wp.array2d(dtype=wp.mat33),
):
    b, p = wp.tid()
    if active[b, p] == 0 or not fits(base_node(x[b, p], 1.0 / dx) - corner[b], window[0], window[1], window[2]):
        x_out[b, p] = x[b, p]
        F_out[b, p] = F[b, p]
        return
    moved = x[b, p] + step[b] * v[b, p]
    x_out[b, p] = wp.vec3(
        wp.clamp(moved[0], 2.0 * dx, upper[0]), wp.clamp(moved[1], 2.0 * dx, upper[1]), wp.clamp(moved[2], 2.0 * dx, upper[2]))
    stretched = (wp.identity(n=3, dtype=float) + step[b] * C[b, p]) * F[b, p]
    if yield_stress[b, p] < ELASTIC:
        F_out[b, p] = yielded(stretched, closest_rotation(stretched), mu[b, p], yield_stress[b, p], viscosity[b], step[b])
    else:
        F_out[b, p] = stretched


@wp.kernel(enable_backward=False)
def teams_to_velocity_gradient(
    x: wp.array2d(dtype=wp.vec3), active: wp.array2d(dtype=int), dx: float, corner: wp.array(dtype=wp.vec3i),
    of_v: wp.array2d(dtype=wp.vec3), of_C: wp.array2d(dtype=wp.mat33),
    of_velocity: wp.array4d(dtype=wp.vec3),
):
    """What ``gather_velocity`` passes back to the grid, added up by teams of 32 threads as in ``teams_to_grid``."""
    b, team, lane = wp.tid()
    p = team * TEAM + lane
    inv_dx = 1.0 / dx
    here = p < x.shape[1]
    if here:
        here = active[b, p] != 0
    base = wp.vec3i(NOWHERE, NOWHERE, NOWHERE)
    fx = wp.vec3(0.0)
    flat = wp.vec3(0.0)
    turn = wp.mat33(0.0)
    if here:
        place = base_node(x[b, p], inv_dx)
        here = fits(place - corner[b], of_velocity.shape[1], of_velocity.shape[2], of_velocity.shape[3])
        if here:
            base = place - corner[b]
            fx = x[b, p] * inv_dx - wp.vec3(float(place[0]), float(place[1]), float(place[2]))
            flat = of_v[b, p]
            turn = of_C[b, p] * (4.0 * inv_dx)
    w = spline(fx)
    low = lowest_of_team(base)
    first = base - low
    near = here and first[0] <= 3 and first[1] <= 3 and first[2] <= 3
    most = wp.vec3i(0, 0, 0)
    if near:
        most = wp.vec3i(-first[0], -first[1], -first[2])
    most = lowest_of_team(most)
    if low[0] < NOWHERE:
        for i in range(3 - most[0]):
            for j in range(3 - most[1]):
                for k in range(3 - most[2]):
                    a = i - first[0]
                    c = j - first[1]
                    d = k - first[2]
                    add = wp.vec4(0.0, 0.0, 0.0, 0.0)
                    if near and a >= 0 and a < 3 and c >= 0 and c < 3 and d >= 0 and d < 3:
                        weight = w[a, 0] * w[c, 1] * w[d, 2]
                        value = weight * (flat + turn * (wp.vec3(float(a), float(c), float(d)) - fx))
                        add = wp.vec4(value[0], value[1], value[2], weight)
                    total = sum_of_team(add)
                    if lane == 0 and total[3] > 0.0:
                        wp.atomic_add(of_velocity, b, low[0] + i, low[1] + j, low[2] + k, wp.vec3(total[0], total[1], total[2]))
    if here and not near:
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    weight = w[i, 0] * w[j, 1] * w[k, 2]
                    wp.atomic_add(of_velocity, b, base[0] + i, base[1] + j, base[2] + k, weight * (flat + turn * (wp.vec3(float(i), float(j), float(k)) - fx)))


def rotation_vector(turn: torch.Tensor) -> torch.Tensor:
    """Axis times angle of rotation matrices (..., 3, 3)."""
    sine = 0.5 * torch.stack((turn[..., 2, 1] - turn[..., 1, 2], turn[..., 0, 2] - turn[..., 2, 0], turn[..., 1, 0] - turn[..., 0, 1]), -1)
    size = sine.norm(dim=-1)
    angle = torch.atan2(size, 0.5 * (turn.diagonal(dim1=-2, dim2=-1).sum(-1) - 1))
    return sine * (angle / size.clamp_min(1e-12))[..., None]


def part_reach(planes: torch.Tensor) -> torch.Tensor:
    """``Bodies.reach`` (B, G) of convex parts with ``planes`` (B, G, K, 4).

    The reach is that of the farthest corner, where three planes meet inside all others. A part without an end
    in some direction, or without corners, gets an endless reach and is never skipped.
    """
    planes = planes.double()
    normal, offset = planes[..., :3], planes[..., 3] + TOUCH_M
    device, count = planes.device, planes.shape[2]
    endless = torch.full(planes.shape[:2], 1.0e9, device=device, dtype=planes.dtype)
    if count < 4 or not planes.shape[1]:
        return endless.float()
    three = torch.combinations(torch.arange(count, device=device), 3)
    meet, at = normal[:, :, three], offset[:, :, three]
    real = torch.linalg.det(meet).abs() > 1e-6
    corner = torch.linalg.solve(torch.where(real[..., None, None], meet, torch.eye(3, device=device, dtype=planes.dtype)), at)
    inside = (torch.einsum("bgmi,bgki->bgmk", corner, normal) <= offset[:, :, None] + 1e-6).all(-1) & real
    reach = corner.norm(dim=-1).masked_fill(~inside, 0).amax(-1)
    directions = torch.cartesian_prod(*[torch.arange(-1, 2, device=device, dtype=planes.dtype)] * 3)
    directions = torch.nn.functional.normalize(directions[directions.abs().sum(1) > 0], dim=1)
    bounded = (torch.einsum("bgki,di->bgkd", normal, directions).amax(2) > 0.05).all(-1) & inside.any(-1)
    return torch.where(bounded, 1.01 * reach, endless).float()


def wave_speed(mu: torch.Tensor, lam: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
    return ((lam + 2 * mu) / density).sqrt()


class _State:
    SHAPES = (("x", wp.vec3), ("v", wp.vec3), ("C", wp.mat33), ("F", wp.mat33))

    def __init__(self, scenes, particles, device, grad):
        for name, dtype in self.SHAPES:
            setattr(self, name, wp.zeros((scenes, particles), dtype=dtype, device=device, requires_grad=grad))

    def load(self, values):
        for (name, dtype), value in zip(self.SHAPES, values):
            wp.copy(getattr(self, name), wp.from_torch(value.contiguous(), dtype=dtype))

    def read(self):
        return tuple(wp.to_torch(getattr(self, name)).detach().clone() for name, _ in self.SHAPES)

    def adjoint(self):
        return tuple(wp.to_torch(getattr(self, name).grad).detach().clone() for name, _ in self.SHAPES)


def with_others(state: type[_State], bonded: bool, still: bool) -> type[_State]:
    """That state for several objects, with what the friction between them and on still points remembers and how worn their bonds are."""
    return type(state.__name__, (state,), {"SHAPES": (*state.SHAPES, ("drawn", wp.vec3), *((("worn", wp.float32),) if bonded else ()), *((("rubbed", wp.vec3),) if still else ()))})


BALANCED = Reuse()


class _Rollout(Meeting):
    """One batch of scenes prepared for stepping, with buffers reused between segments."""

    State = _State
    modules = (__name__, meeting.__name__)  # with the kernels it launches

    def __init__(self, scene: Scene, x0: torch.Tensor, active: torch.Tensor, volume: torch.Tensor, yield_stress: torch.Tensor, viscosity: torch.Tensor, density: torch.Tensor, config: SceneMPMConfig, scene_of: torch.Tensor | None, start: torch.Tensor, strength: torch.Tensor, hold: torch.Tensor, hold_row: torch.Tensor, share: torch.Tensor, copies: torch.Tensor | None, still: Still | None):
        wp.init()
        self.share, self.hold_row = share, hold_row
        self.config, self.scene, self.strength, self.hold = config, scene, strength, hold
        self.held = bool((hold > 0).any())
        self.device = str(x0.device)
        self.batch, self.count = x0.shape[:2]
        big = torch.tensor(torch.inf, device=x0.device)
        first = torch.where(active[..., None], x0, big).amin(1)
        last = torch.where(active[..., None], x0, -big).amax(1)
        # Where the box around the object goes when a body carries it along.
        corner = torch.cartesian_prod(*[torch.arange(2, device=x0.device)] * 3)
        box = torch.where(corner[None].bool(), last[:, None], first[:, None])
        used = scene.body_planes[..., 0, 3] > -1
        turn = scene.body_rotation @ scene.body_rotation[:, :1].mT
        carried = torch.einsum("btgij,bgkj->btgki", turn, box[:, None] - scene.body_position[:, 0, :, None]) + scene.body_position[:, :, :, None]
        carried = torch.where(used[:, None, :, None, None], carried, box[:, None, None])
        if carried.shape[2]:
            first, last = first.minimum(carried.amin((1, 2, 3))), last.maximum(carried.amax((1, 2, 3)))
        fall = self._fall(x0, active)
        first, last = first.minimum(first + fall), last.maximum(last + fall)
        # On a lattice fixed in space, so that a small move of the object does not move the grid.
        self.origin = ((first - config.margin_m) / config.dx).floor() * config.dx
        size = (last - self.origin).amax(0) + config.margin_m
        self.shape = tuple(int(math.ceil(float(v) / config.dx)) + 1 for v in size)
        nodes = self.batch * math.prod(self.shape)
        if nodes > config.max_grid_nodes:
            raise ValueError(f"Grid {self.batch}x{self.shape} has {nodes} nodes, above the limit of {config.max_grid_nodes}")
        self.upper = wp.vec3(*((n - 3) * config.dx for n in self.shape))
        self.active_mask = active
        vec = lambda value: wp.from_torch(value.contiguous().float(), dtype=wp.vec3)
        self.active = wp.from_torch(active.int().contiguous(), dtype=wp.int32)
        self.volume = wp.from_torch(volume.float().contiguous(), dtype=wp.float32)
        # What each particle weighs in its row, and what of that counts where a body touches it: not a small share in an
        # object that others own. Otherwise a finger on one object would pull another along. ``owned`` is what those who
        # are in an object mostly have of it; where all have little, it is theirs all the same.
        self.weighs = wp.from_torch((volume * share).float().contiguous(), dtype=wp.float32)
        part = share * active * volume
        owned = (part * share).sum(1, keepdim=True) / part.sum(1, keepdim=True).clamp_min(1e-20)
        own = True if copies is None else share >= 0.5 * owned
        self.grips = wp.from_torch((volume * share * own).float().contiguous(), dtype=wp.float32)
        self.initial = wp.zeros((self.batch, self.count), dtype=wp.mat33, device=self.device)
        self.gravity = vec(scene.gravity)
        self.yield_values, self.yield_stress = yield_stress, wp.from_torch(yield_stress.contiguous(), dtype=wp.float32)
        self.viscosity = wp.from_torch(viscosity.float().contiguous(), dtype=wp.float32)
        self.plane_friction = wp.from_torch(scene.plane_friction.float().contiguous(), dtype=wp.float32)
        self.writers = max(int(((volume > 0) & active).sum(1).max()), 1)  # particles with volume, which stand first
        self.density_values, self.density = density, wp.from_torch(density.contiguous(), dtype=wp.float32)
        self.heaviest = wp.from_torch((density * active).amax(1).contiguous(), dtype=wp.float32)  # density of each scene, to tell empty nodes
        self.plane_point, self.plane_normal = vec(scene.plane_point - self.origin), vec(scene.plane_normal)
        self.reach = part_reach(scene.body_planes)
        self.needs = wp.zeros(self.batch, dtype=wp.int32, device=self.device)  # substeps of each scene in this frame
        self.uneven = False  # whether they differ
        self.scratch = None
        self.taped, self.tapes, self.tape_grids = None, {}, {}
        self.clock = wp.zeros(1, dtype=wp.int32, device=self.device)  # substeps of this frame that captured graphs have done
        self.graphs, self.grids = {}, {}
        self.corner = wp.zeros(self.batch, dtype=wp.vec3i, device=self.device)
        self.lost = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.look(self.whole())
        self.prepare_meeting(x0, scene_of, start, copies, still)

    def begin(self, x0, moving, start):
        """The first state, from the places, velocities and deformations of the particles."""
        return (x0 - self.origin[:, None]).contiguous(), moving, torch.zeros_like(start).contiguous(), start.contiguous()

    def parts(self, mu, lam):
        """What stays the same through the motion and has a gradient, with its Warp type."""
        return (mu, wp.float32), (lam, wp.float32), (self.density_values, wp.float32), (self.yield_values, wp.float32), (self.strength, wp.float32), (self.hold, wp.float32), (self.hold_row, wp.float32), (self.share, wp.float32), (wp.to_torch(self.weighs), wp.float32)

    def material(self, mu, lam):
        return tuple(wp.from_torch(value.contiguous(), dtype=dtype) for value, dtype in self.parts(mu, lam))

    def _fall(self, x0: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """How far each scene (B, 3) can fall: to its plane, or freely for the whole clip."""
        scene = self.scene
        strength = scene.gravity.norm(dim=-1)
        down = scene.gravity / strength.clamp_min(1e-9)[:, None]
        distance = 0.5 * strength * scene.intervals_s.sum(1).square()
        toward = -(down * scene.plane_normal).sum(-1)  # 0 without a plane
        height = ((x0 - scene.plane_point[:, None]) * scene.plane_normal[:, None]).sum(-1)
        height = height.masked_fill(~active, -torch.inf).amax(1).clamp_min(0)
        to_plane = torch.where(toward > 1e-3, height / toward.clamp_min(1e-3), torch.inf)
        return (down * distance.minimum(to_plane)[:, None]).float()

    def bodies(self, frame: int, x: torch.Tensor) -> Bodies:
        """The bodies near enough to the object at ``x`` to touch it during this frame."""
        scene = self.scene
        out = Bodies()
        interval = scene.intervals_s[:, frame, None, None]
        big = torch.tensor(torch.inf, device=x.device)
        low = (torch.where(self.active_mask[..., None], x, big).amin(1) + self.origin)[:, None]
        high = (torch.where(self.active_mask[..., None], x, -big).amax(1) + self.origin)[:, None]
        reach = 1.8 * scene.body_planes[..., 3].amax(-1, keepdim=True) + 0.5 * self.config.margin_m  # corners stick out beyond the planes
        first, last = scene.body_position[:, frame], scene.body_position[:, frame + 1]
        near = ((first.maximum(last) + reach > low) & (first.minimum(last) - reach < high)).all(-1)
        near = (near & (scene.body_planes[..., 0, 3] > -1)).any(0).nonzero()[:, 0]
        now, following = scene.body_rotation[:, frame, near], scene.body_rotation[:, frame + 1, near]
        angular = rotation_vector(following @ now.mT) / interval
        linear = (last - first)[:, near] / interval
        vec = lambda value, dtype: wp.from_torch(value.contiguous().float(), dtype=dtype)
        out.position = vec(first[:, near] - self.origin[:, None], wp.vec3)
        out.rotation, out.linear, out.angular = vec(now, wp.mat33), vec(linear, wp.vec3), vec(angular, wp.vec3)
        out.planes = vec(scene.body_planes[:, near], wp.vec4)
        out.reach = wp.from_torch(self.reach[:, near].contiguous(), dtype=wp.float32)
        out.name = wp.from_torch(near.int().contiguous(), dtype=wp.int32)
        out.count = len(near)
        return out

    def balance(self, x, x0, volume):
        """Set the stress with which the first frame rests on its support and on the bodies that touch it."""
        scene, active = self.scene, self.active_mask
        flat = lambda value: value.flatten(1)
        sizes = active.sum(1).tolist()  # those stand first
        keys = fingerprints(x0 * active[..., None], active, volume * active, scene.gravity, scene.plane_point, scene.plane_normal,
                            flat(scene.body_rotation[:, 0]), flat(scene.body_position[:, 0]), flat(scene.body_planes), torch.full_like(volume[:, :1], self.config.dx))
        parts = BALANCED(keys, lambda new: [part[:sizes[index]].clone() for index, part in zip(new.tolist(), self._balancing(x, volume, new))], x.device)
        stress = torch.zeros(*active.shape, 3, 3, device=x.device)
        for index, part in enumerate(parts):
            stress[index, :len(part)] = part
        self.initial = wp.from_torch((stress * self.density_values[..., None, None]).contiguous(), dtype=wp.mat33)

    def _balancing(self, x, volume, chosen):
        """That stress at unit density for the ``chosen`` scenes."""
        scene, dx = self.scene, self.config.dx
        nodes = torch.stack(torch.meshgrid(*(torch.arange(n, device=x.device) for n in self.shape), indexing="ij"), -1) * dx
        fixed = torch.zeros((len(chosen), *self.shape), dtype=torch.bool, device=x.device)
        supported = torch.zeros_like(fixed)
        for row, b in enumerate(chosen.tolist()):
            world = nodes + self.origin[b]
            normal = scene.plane_normal[b]
            if normal.norm() > 0.5:
                supported[row] = ((world - scene.plane_point[b]) * normal).sum(-1) <= 0
            for body in range(scene.body_position.shape[2]):
                local = (world - scene.body_position[b, 0, body]) @ scene.body_rotation[b, 0, body]
                planes = scene.body_planes[b, body]
                fixed[row] |= (local @ planes[:, :3].T - planes[:, 3]).amax(-1) < 0.5 * dx  # the grid resolves a surface to half a cell
        stress, self.balance_report = balancing_stress(
            x[chosen], self.active_mask[chosen], volume[chosen], scene.gravity[chosen], 1.0, dx, self.shape,
            fixed=fixed, supported=supported, normal=scene.plane_normal[chosen])
        return stress

    def around(self, frame: int, x, v):
        """The window of the grid that each object stays in during this frame: first node (B, 3) and common size.

        Half as much again as the fastest particle or body moves is left on every side. Should a particle still
        leave its window, ``lost`` tells, and the frame is repeated on the whole grid.
        """
        scene, dx, big = self.scene, self.config.dx, torch.tensor(torch.inf, device=x.device)
        mask, interval = self.active_mask[..., None], scene.intervals_s[:, frame].max()
        fastest = (v * mask).norm(dim=-1).max() * interval
        if scene.body_position.shape[2]:
            used = scene.body_planes[..., 0, 3] > -1
            shift = (scene.body_position[:, frame + 1] - scene.body_position[:, frame]).norm(dim=-1)
            turn = rotation_vector(scene.body_rotation[:, frame + 1] @ scene.body_rotation[:, frame].mT).norm(dim=-1)
            fastest = fastest.maximum(((shift + turn * self.reach.clamp(max=1.0)) * used).max())
        spare = torch.ceil(1.5 * fastest / dx) + 2
        first = torch.floor(torch.where(mask, x, big).amin(1) / dx) - spare
        last = torch.floor(torch.where(mask, x, -big).amax(1) / dx) + spare + 3
        needed = (last - first).amax(0).tolist()
        if not all(math.isfinite(need) for need in needed):
            return self.whole()
        size = [min(WINDOW_STEP * math.ceil(need / WINDOW_STEP), full) for need, full in zip(needed, self.shape)]
        room = torch.tensor([full - part for full, part in zip(self.shape, size)], device=x.device)
        return first.clamp_min(0).minimum(room).int(), tuple(size)

    def whole(self):
        return torch.zeros(self.batch, 3, dtype=torch.int32, device=self.active_mask.device), self.shape

    def look(self, window):
        """Use this window from now on."""
        corner, self.window = window
        wp.copy(self.corner, wp.from_torch(corner.contiguous(), dtype=wp.vec3i))
        self.lost.zero_()

    def _grids(self, grad):
        make = lambda dtype: wp.zeros((self.batch, *self.window), dtype=dtype, device=self.device, requires_grad=grad)
        pushed, kept, stopped = (wp.zeros((self.batch, self.count), dtype=wp.vec3, device=self.device, requires_grad=grad) for _ in range(3))
        gathered = [wp.zeros((self.batch, self.count), dtype=kind, device=self.device, requires_grad=grad) for kind in (wp.vec3, wp.mat33)] if self.shared else []
        return make(wp.vec3), make(wp.float32), make(wp.vec3), make(wp.vec2), (pushed, stopped), kept, gathered, *(() if self.bonds is None else (make(kind) for kind in BOND_GRIDS))

    @staticmethod
    def clear(grids):
        """Empty the sums. ``update_grid`` writes every velocity, so those need no clearing."""
        momentum, mass, _, touched, _, _, _, *room = grids
        for sums in (momentum, mass, touched, *room):
            sums.zero_()

    def refresh(self, grids):
        """``clear`` for a forward run."""
        self.clear(grids)

    def step(self, before, after, grids, material, step, bodies, substep, grouped=False, tape=None):
        """One substep. ``grouped`` adds up particles by teams, whose way back ``tape`` learns from the plain kernel."""
        c, momentum, mass, velocity, touched, (pushed, stopped), kept, gathered, *room = self.config, *grids
        mu, lam, density, yield_stress, strength, hold, hold_row, share, weighs = material
        if bodies.count:
            wp.launch(mark_touched, dim=(self.batch, self.writers), device=self.device,
                      inputs=[constant(before.x), self.active, bodies, step, substep, self.clock, c.dx, self.grips, density, yield_stress, self.corner], outputs=[touched])
        flying = self.stay(before, self.push_off(before, after, self.push(before, after, pushed, density, hold, share, step, tape), stopped, step, tape), kept, hold, step)
        values = [before.x, flying, before.C, before.F, self.active, weighs, self.initial, mu, lam, step, density, c.dx, self.corner, self.lost]
        if grouped and wp.get_device(self.device).is_cuda:
            wp.launch_tiled(teams_to_grid, dim=(self.batch, math.ceil(self.writers / TEAM)), block_dim=TEAM, device=self.device,
                            inputs=values, outputs=[momentum, mass], record_tape=False)
            if tape is not None:
                tape.record_launch(particles_to_grid, (self.batch, self.writers), 0, values, [momentum, mass], self.device, block_dim=256)
        else:
            wp.launch(particles_to_grid, dim=(self.batch, self.writers), device=self.device, inputs=values, outputs=[momentum, mass])
        self.grip(touched, room)
        wp.launch(update_grid, dim=(self.batch, *self.window), device=self.device, inputs=[
            momentum, mass, self.gravity, self.plane_point, self.plane_normal, bodies, step, substep, self.clock, c.dx, self.heaviest,
            self.plane_friction, touched, self.viscosity, c.particle_volume_m3, self.corner], outputs=[velocity])
        velocity = self.join(before, after, before.x, velocity, mass, room, strength, hold_row, step, tape)
        by_teams = tape is not None and grouped and wp.get_device(self.device).is_cuda
        if self.shared:
            self.gather(before.x, gathered, velocity, tape if by_teams else None)
            self.combine(gathered, after, share)
            wp.launch(move_particles, dim=(self.batch, self.count), device=self.device, inputs=[
                before.x, before.F, self.active, after.v, after.C, wp.vec3i(*self.window), step, mu, yield_stress, self.viscosity, c.dx, self.upper, self.corner], outputs=[after.x, after.F])
            return
        wp.launch(grid_to_particles, dim=(self.batch, self.count), device=self.device, record_tape=not by_teams, inputs=[
            before.x, before.F, self.active, velocity, step, mu, yield_stress, self.viscosity, c.dx, self.upper, self.corner], outputs=[after.x, after.v, after.C, after.F])
        if by_teams:
            tape.record_func(lambda: self._gather_back(before.x, (after.v, after.C), velocity), [before.x, velocity, after.v, after.C])
            tape.record_launch(move_particles, (self.batch, self.count), 0, [
                before.x, before.F, self.active, after.v, after.C, wp.vec3i(*self.window), step, mu, yield_stress, self.viscosity, c.dx, self.upper, self.corner],
                [after.x, after.F], self.device, block_dim=256)

    def gather(self, place, gathered, velocity, tape):
        """Velocities and slopes at ``place``, whose way back goes by teams if there is a ``tape`` for that."""
        wp.launch(gather_velocity, dim=(self.batch, self.count), device=self.device, record_tape=tape is None,
                  inputs=[place, self.active, velocity, self.config.dx, self.corner], outputs=gathered)
        if tape is not None:
            tape.record_func(lambda: self._gather_back(place, gathered, velocity), [place, velocity, *gathered])

    def pace(self, needs: list[int], interval: torch.Tensor):
        """Set the substeps of each scene for this frame, which last (B,) ``interval``. Returns their length and the most."""
        count = torch.tensor(needs, dtype=torch.int32, device=interval.device)
        wp.copy(self.needs, wp.from_torch(count, dtype=wp.int32))
        self.uneven = len(set(needs)) > 1
        step = interval / count if self.uneven else interval / needs[0]
        return wp.from_torch(step.contiguous().float(), dtype=wp.float32), max(needs)

    def advance_one(self, before, after, moved, grids, material, step, bodies, substep, **how):
        """One substep of the scenes that are not done yet. ``moved`` is room for a state."""
        if not self.uneven:
            return self.step(before, after, grids, material, step, bodies, substep, **how)
        self.step(before, moved, grids, material, step, bodies, substep, **how)
        for name, _ in self.State.SHAPES:
            if getattr(before, name).ptr == getattr(after, name).ptr:
                continue  # does not change
            wp.launch(wait_when_done, dim=(self.batch, self.count), device=self.device, inputs=[
                getattr(before, name), getattr(moved, name), self.needs, substep, self.clock], outputs=[getattr(after, name)])

    def _gather_back(self, place, gathered, velocity):
        """The way back through ``gather_velocity``: by teams to the grid, by Warp to the places of the particles."""
        dx = self.config.dx
        wp.launch_tiled(teams_to_velocity_gradient, dim=(self.batch, math.ceil(self.count / TEAM)), block_dim=TEAM, device=self.device, record_tape=False,
                        inputs=[place, self.active, dx, self.corner, gathered[0].grad, gathered[1].grad], outputs=[velocity.grad])
        # Warp adds to the gradient that belongs to an array by itself, so this one must have none.
        wp.launch(gather_velocity, dim=(self.batch, self.count), device=self.device, record_tape=False, adjoint=True,
                  inputs=[place, self.active, constant(velocity), dx, self.corner], outputs=list(gathered),
                  adj_inputs=[place.grad, None, None, None, None], adj_outputs=[value.grad for value in gathered])

    def _load_kernels(self):
        for module in self.modules:
            wp.load_module(module, device=self.device)

    def _captured(self, material, step, bodies):
        """The commands of ``GRAPH_SUBSTEPS`` substeps, recorded once for each number of bodies and window size.

        A recording keeps its scalars and its arrays. What changes between frames is therefore copied into the
        arrays that it was made with, and the time within the frame is counted on the GPU.
        """
        key = bodies.count, self.window, self.variant, self.still_room, self.uneven
        if key not in self.graphs:
            own, own_step = Bodies(), wp.clone(step)
            own.count = bodies.count
            for name in BODY_ARRAYS:
                setattr(own, name, wp.clone(getattr(bodies, name)))
            self._load_kernels()
            now, following, moved = self.scratch
            grids = self.grids[self.window]
            with wp.ScopedCapture(device=self.device, force_module_load=False) as capture:
                for index in range(GRAPH_SUBSTEPS):
                    self.refresh(grids)
                    self.advance_one(now, following, moved, grids, material, own_step, own, index, grouped=True)
                    now, following = following, now
                wp.launch(tick, dim=1, inputs=[self.clock, GRAPH_SUBSTEPS], device=self.device, record_tape=False)
            self.graphs[key] = capture.graph, own, own_step, material
        graph, own, own_step, _ = self.graphs[key]
        wp.copy(own_step, step)
        if bodies.count:
            for name in BODY_ARRAYS:
                wp.copy(getattr(own, name), getattr(bodies, name))
        return graph

    def room(self):
        return tuple(self.State(self.batch, self.count, self.device, False) for _ in range(3))

    def advance(self, values, material, step, bodies, start, stop, keep_every=None):
        """Forward only. Returns the final state, or the states before every ``keep_every`` substeps."""
        if self.scratch is None:
            self.scratch = self.room()
        if self.window not in self.grids:
            self.grids[self.window] = self._grids(False)
        now, following, moved = self.scratch
        grids = self.grids[self.window]
        now.load(values)
        kept = []
        if start == 0 and stop >= GRAPH_SUBSTEPS and wp.get_device(self.device).is_cuda and not (keep_every or 0) % GRAPH_SUBSTEPS:
            self.meet(wp.to_torch(now.x), wp.to_torch(now.v), step)
            graph, variant = self._captured(material, step, bodies), (self.variant, self.still_room)
            self.clock.zero_()
            for done in range(0, stop - stop % GRAPH_SUBSTEPS, GRAPH_SUBSTEPS):
                if keep_every and done % keep_every == 0:
                    kept.append((done, now.read()))
                if done and done % MEET_SUBSTEPS == 0:
                    self.meet(wp.to_torch(now.x), wp.to_torch(now.v), step)
                    if (self.variant, self.still_room) != variant:
                        graph, variant = self._captured(material, step, bodies), (self.variant, self.still_room)
                wp.capture_launch(graph)
            self.clock.zero_()
            start = stop - stop % GRAPH_SUBSTEPS
        for substep in range(start, stop):
            if keep_every and substep % keep_every == 0:
                kept.append((substep, now.read()))
            if substep % MEET_SUBSTEPS == 0:
                self.meet(wp.to_torch(now.x), wp.to_torch(now.v), step)
            self.refresh(grids)
            self.advance_one(now, following, moved, grids, material, step, bodies, substep, grouped=True)
            now, following = following, now
        return kept if keep_every else now.read()

    def _taped(self, length, mu, lam, step, bodies):
        """What it takes to replay ``length`` substeps and go back through them, kept for the next segments like it.

        On the GPU all of it is one recording. Otherwise nearly all the time goes into sending single commands.
        """
        n = self.config.segment_substeps
        if self.taped is None:
            state = lambda grad: self.State(self.batch, self.count, self.device, grad)
            learned = [wp.from_torch(value.clone().contiguous(), dtype=dtype, requires_grad=True) for value, dtype in self.parts(mu, lam)]
            self.taped = [state(True) for _ in range(n + 1)], [], state(False), state(False), learned
        states, moved, first, seed, learned = self.taped
        if self.window not in self.tape_grids:
            if len(self.tape_grids) >= 4:  # recordings hold on to their grids
                self.tape_grids.clear()
                self.tapes.clear()
            self.tape_grids[self.window] = []
        grids = self.tape_grids[self.window]
        while len(grids) < length:
            grids.append(self._grids(True))
        while self.uneven and len(moved) < length:
            moved.append(self.State(self.batch, self.count, self.device, True))
        key = length, bodies.count, self.window, self.variant, self.still_room, self.uneven
        if key in self.tapes:
            return self.tapes[key]
        own, own_step = Bodies(), wp.clone(step)
        own.count = bodies.count
        for name in BODY_ARRAYS:
            setattr(own, name, wp.clone(getattr(bodies, name)))

        def replay():
            for state in (*states[:length + 1], *(moved[:length] if key[-1] else ())):
                for name, _ in self.State.SHAPES:
                    getattr(state, name).grad.zero_()
            for grid in grids[:length]:
                self.clear(grid)
                for array in grid:
                    for one in array if isinstance(array, (list, tuple)) else (array,):
                        one.grad.zero_()
            for value in learned:
                value.grad.zero_()
            for name, _ in self.State.SHAPES:
                wp.copy(getattr(states[0], name), getattr(first, name))
            tape = wp.Tape()
            with tape:
                for index in range(length):
                    self.advance_one(states[index], states[index + 1], moved[index] if key[-1] else None, grids[index], learned, own_step, own, index, grouped=True, tape=tape)
            for name, _ in self.State.SHAPES:
                wp.copy(getattr(states[length], name).grad, getattr(seed, name))
            tape.backward()
            return tape

        graph = tape = None
        if wp.get_device(self.device).is_cuda:
            self._load_kernels()
            with wp.ScopedCapture(device=self.device, force_module_load=False) as capture:
                tape = replay()
            graph = capture.graph
        self.tapes[key] = graph, replay, own, own_step, tape
        return self.tapes[key]

    def differentiate(self, values, adjoint, mu, lam, step, bodies, start, stop):
        """Replay substeps on a tape and pull ``adjoint`` back to the state before ``start``."""
        self.meet(values[0], values[1], step)
        graph, replay, own, own_step, _ = self._taped(stop - start, mu, lam, step, bodies)
        states, moved, first, seed, learned = self.taped
        first.load(values)
        seed.load(adjoint)
        wp.copy(own_step, step)
        if bodies.count:
            for name in BODY_ARRAYS:
                wp.copy(getattr(own, name), getattr(bodies, name))
        self.clock.fill_(start)  # the recording counts its substeps from here
        if graph is None:
            replay()
        else:
            wp.capture_launch(graph)
        self.clock.zero_()
        return states[0].adjoint(), *(wp.to_torch(value.grad).clone() for value in learned)


def placed(values: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """``values`` (B, N, ...) in the ``order`` (B, N)."""
    return values.gather(1, order.view(*order.shape, *[1] * (values.ndim - 2)).expand_as(values)).contiguous()


def together(x: torch.Tensor, active: torch.Tensor, volume: torch.Tensor, dx: float) -> torch.Tensor:
    """Order (B, N) in which particles that lie together stand together, for ``teams_to_grid``: along a Morton curve."""
    cell = torch.floor(x.nan_to_num(nan=0.0) / dx).long().clamp(0, 2**16 - 1)
    for shift, mask in ((16, 0x0000FF0000FF), (8, 0x00F00F00F00F), (4, 0x0C30C30C30C3), (2, 0x249249249249)):
        cell = (cell | (cell << shift)) & mask
    curve = cell[..., 0] | (cell[..., 1] << 1) | (cell[..., 2] << 2)
    return curve.masked_fill(volume == 0, 2**62).masked_fill(~active, 2**62 + 1).argsort(dim=1, stable=True)


def of_scene(limits: list[float], scene_of: torch.Tensor | None) -> list[float]:
    """The shortest step of each scene for all of its rows, so that its objects meet at the same moments."""
    if scene_of is None:
        return limits
    shortest = {}
    for limit, scene in zip(limits, scene_of.tolist()):
        shortest[scene] = min(limit, shortest.get(scene, math.inf))
    return [shortest[scene] for scene in scene_of.tolist()]


class _SceneRollout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0, mu, lam, active, volume, yield_stress, viscosity, density, scene, config, bent, deform, moving, scene_of, strength, partner, hold, hold_row, share, copies, still):
        order = together(x0 - torch.where(active[..., None], x0, torch.inf).amin(1, keepdim=True), active, volume, config.dx)
        back = order.argsort(1)
        x0, active, volume = placed(x0, order), active.gather(1, order), volume.gather(1, order)
        mu, lam, density, yield_stress, strength, hold, hold_row, share = (placed(value, order) for value in (mu, lam, density, yield_stress, strength, hold, hold_row, share))
        moving = torch.zeros_like(x0) if moving is None else (placed(moving, order) * active[..., None]).contiguous()
        bent = None if bent is None else placed(bent, order)
        if config.total_lagrangian:
            from .reference_mpm import ReferenceRollout as Rollout
        else:
            Rollout = _Rollout
        batch, count = x0.shape[:2]
        identity = torch.eye(3, device=x0.device).expand(batch, count, 3, 3)
        start = identity if bent is None else bent.float()
        moved = lambda names: None if names is None else placed(torch.where(names < 0, -1, names // count * count + back[(names // count).clamp_min(0), names % count]), order)
        copies = moved(copies)
        run = Rollout(scene, x0, active, volume, yield_stress, viscosity, density, config, scene_of, start, strength, hold, hold_row, share, copies, still)
        state = run.begin(x0, moving, start)
        if scene_of is not None:
            run.State, state = with_others(run.State, partner is not None, still is not None), (*state, torch.zeros_like(x0))
        if partner is not None:
            run.prepare_bonds(moved(partner))
            state = *state, torch.zeros_like(strength)
        if still is not None:
            state = *state, torch.zeros_like(x0)
        material = run.material(mu, lam)
        # Each scene by its own stiffest particle: how often particles and grid exchange their motion also damps it, so that
        # a scene would otherwise move differently next to a stiffer one.
        limits = [config.cfl * config.dx / speed for speed in (wave_speed(mu, lam, density) * active).amax(1).tolist()]
        limits = of_scene(limits, scene_of)
        if config.start_in_equilibrium:
            run.balance(state[0], x0, volume)
        # Without gradients only the positions of every frame are kept, and the deformation where it is asked for.
        keep = any(ctx.needs_input_grad)
        states, substeps, windows = [state], [], []
        positions, deformations = [placed(state[0], back)], [placed(state[3], back)] if deform else []
        for frame in range(scene.intervals_s.shape[1]):
            if config.measured_step and config.total_lagrangian:
                limits = of_scene(run.steady_steps(state, mu, lam, limits), scene_of)
            needs = [config.substeps_per_frame or int(math.ceil(interval / limit)) for interval, limit in zip(scene.intervals_s[:, frame].tolist(), limits)]
            step, steps = run.pace(needs, scene.intervals_s[:, frame])
            bodies, window = run.bodies(frame, state[0]), run.around(frame, state[0], state[1])
            run.look(window)
            following = run.advance(state, material, step, bodies, 0, steps)
            if run.lost.numpy()[0]:
                window = run.whole()
                run.look(window)
                following = run.advance(state, material, step, bodies, 0, steps)
            state = following
            if keep:
                states.append(state)
                windows.append(window)
            positions.append(placed(state[0], back))
            if deform:
                deformations.append(placed(state[3], back))
            substeps.append(needs)
        run.scratch, run.graphs, run.grids = None, {}, {}
        ctx.run, ctx.states, ctx.substeps, ctx.windows, ctx.order, ctx.back = run, states, substeps, windows, order, back
        ctx.save_for_backward(mu, lam)
        ctx.set_materialize_grads(False)
        positions = torch.stack(positions, 1).add_(run.origin[:, None, None])
        deformations = torch.stack(deformations, 1) if deform else torch.zeros(batch, 0, device=x0.device)
        return positions, deformations, torch.tensor([max(needs) for needs in substeps])

    @staticmethod
    def backward(ctx, grad_x, grad_F, _substeps):
        run, (mu, lam) = ctx.run, ctx.saved_tensors
        zeros = tuple(torch.zeros_like(value) for value in ctx.states[0])
        grads = [torch.zeros_like(value) for value, _ in run.parts(mu, lam)]
        adjoint = zeros

        def add_output(adjoint, frame):
            x = adjoint[0] if grad_x is None else adjoint[0] + placed(grad_x[:, frame], ctx.order)
            F = adjoint[3] if grad_F is None else adjoint[3] + placed(grad_F[:, frame], ctx.order)
            return x, adjoint[1], adjoint[2], F, *adjoint[4:]

        material = run.material(mu, lam)
        for frame in reversed(range(len(ctx.substeps))):
            adjoint = add_output(adjoint, frame + 1)
            length = run.config.segment_substeps
            step, steps = run.pace(ctx.substeps[frame], run.scene.intervals_s[:, frame])
            bodies = run.bodies(frame, ctx.states[frame][0])
            run.look(ctx.windows[frame])
            for start, values in reversed(run.advance(ctx.states[frame], material, step, bodies, 0, steps, keep_every=length)):
                adjoint, *more = run.differentiate(values, adjoint, mu, lam, step, bodies, start, min(start + length, steps))
                for grad, part in zip(grads, more):
                    grad += part
        adjoint = add_output(adjoint, 0)
        grad_mu, grad_lam, grad_density, grad_yield, grad_strength, grad_hold, grad_hold_row, grad_share, grad_weighs, *of_reference = grads
        grad_share = grad_share + grad_weighs * wp.to_torch(run.volume)
        grad_x0 = sum(of_reference, adjoint[0])  # the first frame is also where the nodes of each particle are
        run.scratch = run.taped = None
        run.graphs, run.grids, run.tapes, run.tape_grids = {}, {}, {}, {}
        ctx.states = None
        if not all(torch.isfinite(v).all() for v in (grad_mu, grad_lam, grad_density, grad_yield, grad_strength, grad_hold, grad_hold_row, grad_share, grad_x0)):
            raise FloatingPointError("Simulator gradient is not finite")
        of_x0, of_mu, of_lam, of_density, of_yield = (placed(value, ctx.back) for value in (grad_x0, grad_mu, grad_lam, grad_density, grad_yield))
        return of_x0, of_mu, of_lam, None, None, of_yield, None, of_density, *[None] * 6, placed(grad_strength, ctx.back), None, placed(grad_hold, ctx.back), placed(grad_hold_row, ctx.back), placed(grad_share, ctx.back), None, None


class ObjectRows:
    """Every object of every scene as a row of its own, for particles (B, N) of which ``objects`` (B, N) names the object."""

    def __init__(self, objects: torch.Tensor, active: torch.Tensor, most: int):
        if objects.shape != active.shape or objects.is_floating_point():
            raise ValueError("Expected one whole number per particle, the object it belongs to")
        batch, count = objects.shape
        place = torch.arange(batch, device=objects.device)[:, None]
        number = objects.long() - torch.where(active, objects.long(), 2**31).amin()
        span = int(torch.where(active, number, 0).amax()) + 1
        key = place * span + torch.where(active, number, 0)
        # What is not there goes with the first object of its scene, and a scene without particles still has a row.
        first = torch.where(active, key, 2**62).amin(1, keepdim=True)
        key = torch.where(active, key, torch.where(first < 2**62, first, place * span))
        names, row, many = key.flatten().unique(return_inverse=True, return_counts=True)
        self.scene_of = names // span
        if int(self.scene_of.bincount().max()) > most:
            raise ValueError(f"A scene has {int(self.scene_of.bincount().max())} objects, above the limit of {most}")
        order = row.argsort(stable=True)
        slot = torch.empty_like(order)
        slot[order] = torch.arange(len(order), device=order.device) - (many.cumsum(0) - many)[row[order]]
        self.row, self.slot = row.view(batch, count), slot.view(batch, count)
        self.take = order.new_zeros(len(names), int(many.max()))
        self.take[row, slot] = torch.arange(count, device=order.device).expand(batch, count).flatten()
        self.here = torch.arange(self.take.shape[1], device=order.device) < many[:, None]

    def split(self, values: torch.Tensor | None) -> torch.Tensor | None:
        """Values of scenes (B,) or of their particles (B, N, ...) for the rows."""
        if values is None:
            return None
        return values[self.scene_of] if values.ndim == 1 else values[self.scene_of[:, None], self.take]

    def join(self, values: torch.Tensor) -> torch.Tensor:
        """Values (R, T, M, ...) of the rows as (B, T, N, ...) again."""
        return values[self.row, :, self.slot].transpose(1, 2)


class SharedRows(ObjectRows):
    """``ObjectRows`` for particles that belong to object k by ``share`` (B, N, K). Each has a copy in its ``COPIES`` main objects."""

    def __init__(self, share: torch.Tensor, active: torch.Tensor, most: int):
        batch, count, objects = share.shape
        own, which = share.topk(min(COPIES, objects), dim=-1)
        own = own / own.sum(-1, keepdim=True)
        self.copies_each = own.shape[-1]
        here = active[..., None] & (own > 0)
        super().__init__(which.flatten(1), here.flatten(1), most)
        of_copies = super().split
        self.present = of_copies(here.flatten(1)) & self.here
        self.number, self.share = of_copies(which.flatten(1)), of_copies(own.flatten(1)) * self.present
        names = (self.row * self.take.shape[1] + self.slot).view(batch, count, -1).masked_fill(~here, -1)
        names[..., 0] = (self.row * self.take.shape[1] + self.slot).view(batch, count, -1)[..., 0]  # also of what is not there
        names = torch.cat((names, names.new_full((batch, count, COPIES - names.shape[-1]), -1)), -1)
        self.copies = of_copies(names.repeat_interleave(self.copies_each, 1))

    def split(self, values):
        return super().split(values if values is None or values.ndim == 1 else values.repeat_interleave(self.copies_each, 1))

    def join(self, values):
        return values[self.row[:, ::self.copies_each], :, self.slot[:, ::self.copies_each]].transpose(1, 2)


def simulate(x0, E_pa, nu, scene: Scene, config: SceneMPMConfig = SceneMPMConfig(), active=None, volume=None, yield_stress_pa=None, viscosity_pa_s=None, density=None, bent=None, deform=True, velocity=None, objects=None, bond_pa=None, hold_s2=None, share=None, still: Still | None = None):
    """Roll B scenes of N particles forward.

    Returns positions (B, T, N, 3) and deformation gradients (B, T, N, 3, 3), both
    differentiable in ``x0``, ``E_pa``, ``nu``, ``density`` and ``yield_stress_pa``. Each of these four is (B,), or
    (B, N) for a material that varies in the object.
    The stiffest particle of each scene sets its time step, so that a scene moves the same whatever it is batched with.
    ``velocity`` (B, N, 3) is that of the first frame in m/s, at rest by default.
    ``volume`` (B, N) is the relative volume of each particle, equal by default.
    ``yield_stress_pa`` is where the material stops springing back, as in dough; infinite, the default, is elastic. Only
    particles that flow, or slip in the grip of a body, pass a gradient to it.
    ``viscosity_pa_s`` (B,) resists the flow beyond it, 0 by default.
    ``density`` in kg/m3 is ``config.density`` by default.
    ``deform`` False leaves the deformation out, which saves much memory.
    ``bent`` (B, N, 3, 3) is the deformation from the natural shape to the first frame, none by default.
    The returned deformation starts from the first frame and is the elastic part only.
    ``objects`` (B, N) are whole numbers that name the object each particle belongs to, one object by default. Each object
    moves on a grid of its own, so that what merely touches another does not stick to it. They push each other and rub
    with ``scene.plane_friction``, see ``meeting``. The numbers mean nothing else and have no gradient.
    ``bond_pa`` (B, K, K) is how hard the objects with the numbers 0 to K - 1 are stuck to each other where they touch in the
    first frame, in Pa, and has a gradient. The mean of both directions counts. Without it nothing is.
    ``still`` are points around the objects that never move. They cost far less than an object that is held.
    ``share`` (B, N, K) may take the place of ``objects``: how much of each particle belongs to each of K objects, 1 in all. It
    has a gradient. Of each particle the ``COPIES`` largest count. It is held by the mean of their ``hold_s2`` in logarithms.
    ``hold_s2`` (B, K) is how firmly each of these objects is held where it is in the first frame, in newtons for each metre
    and kilogram, and has a gradient. At 0, the default, it is free. At 1e9 or more it stands still, as a table,
    and the gradient has all but vanished.
    """
    if x0.ndim != 3 or any(value.shape not in ((len(x0),), x0.shape[:2]) for value in (E_pa, nu)):
        raise ValueError("Expected x0 (B, N, 3) with one E and one nu per scene or particle")
    scenes = x0.new_ones(len(x0))
    if velocity is not None and velocity.shape != x0.shape:
        raise ValueError("Expected one initial velocity per particle")
    if len(scene.gravity) != len(x0):
        raise ValueError("Scene and particle batch sizes differ")
    active = torch.ones(x0.shape[:2], dtype=torch.bool, device=x0.device) if active is None else active
    volume = torch.ones(x0.shape[:2], device=x0.device) if volume is None else volume.detach()
    if volume.shape != x0.shape[:2] or not (volume >= 0).all():
        raise ValueError("Expected one relative volume per particle, 0 for those that only move along")
    every = lambda value: value if value.ndim == 2 else value[:, None].expand(x0.shape[:2])
    yield_stress = scenes * torch.inf if yield_stress_pa is None else yield_stress_pa.float()
    if yield_stress.shape not in (scenes.shape, x0.shape[:2]) or not (yield_stress >= 0).all():
        raise ValueError("Expected one non-negative yield stress per scene or particle")
    viscosity = torch.zeros_like(scenes) if viscosity_pa_s is None else viscosity_pa_s.detach()
    if viscosity.shape != scenes.shape or not (viscosity >= 0).all():
        raise ValueError("Expected one non-negative viscosity per scene")
    E_pa, nu = E_pa.float(), nu.float()
    E_each, nu_each = every(E_pa), every(nu)
    mu = E_each / (2 * (1 + nu_each))
    lam = E_each * nu_each / ((1 + nu_each) * (1 - 2 * nu_each))
    density = torch.full_like(scenes, config.density) if density is None else density.float()
    if density.shape not in (scenes.shape, x0.shape[:2]) or not (density > 0).all():
        raise ValueError("Expected one positive density per scene or particle")
    if config.start_in_equilibrium and density.ndim == 2:
        raise ValueError("start_in_equilibrium needs one density per scene")
    given = x0.float(), mu, lam, active, volume, every(yield_stress).clamp(max=ELASTIC), viscosity, every(density)
    velocity = None if velocity is None else velocity.detach().float()
    if share is not None and (objects is not None or share.shape[:2] != x0.shape[:2] or not (share >= 0).all()):
        raise ValueError("Expected either objects or the share (B, N, K) of each particle in them")
    if still is not None and objects is None and share is None:
        objects = torch.zeros(x0.shape[:2], dtype=torch.long, device=x0.device)
    told = objects is not None or share is not None
    if bond_pa is not None and (not told or bond_pa.ndim != 3 or bond_pa.shape[0] != len(x0) or bond_pa.shape[1] != bond_pa.shape[2] or not (bond_pa >= 0).all()):
        raise ValueError("Expected objects, and the non-negative strength (B, K, K) with which each two of them stick together")
    if hold_s2 is not None and (not told or hold_s2.ndim != 2 or len(hold_s2) != len(x0) or not (hold_s2 >= 0).all()):
        raise ValueError("Expected objects, and how firmly each of them is held, (B, K) and not negative")
    nothing = x0.new_zeros(x0.shape[:2]).float()
    if not told:
        positions, deformation, substeps = _SceneRollout.apply(*given, scene, config, bent, deform, velocity, None, nothing, None, nothing, nothing, nothing + 1, None, None)
    else:
        if config.start_in_equilibrium:
            raise ValueError("start_in_equilibrium does not know yet how one object carries another")
        rows = ObjectRows(objects, active, config.max_objects) if share is None else SharedRows(share.float(), active, config.max_objects)
        given = [rows.split(value) for value in given]
        given[3] = given[3] & (rows.here if share is None else rows.present)
        rowed = Scene(**{key: getattr(scene, key)[rows.scene_of] for key in Scene.KEYS})
        partner, strength, hold = None, x0.new_zeros(rows.here.shape).float(), x0.new_zeros(rows.here.shape).float()
        if share is None:
            number, belongs, copies = rows.split(objects.long()), x0.new_ones(rows.here.shape).float(), None
        else:
            number, belongs, copies = rows.number, rows.share, rows.copies
        for name, told in (("bond_pa", bond_pa), ("hold_s2", hold_s2)):
            if told is not None and not ((number >= 0) & (number < told.shape[1]))[given[3]].all():
                raise ValueError(f"{name} needs objects that are numbered from 0 on")
        if hold_s2 is not None:  # a row without particles is held by nothing
            which = torch.where(given[3], number, -1).amax(1)
            hold = torch.where(which >= 0, hold_s2.float()[rows.scene_of, which.clamp_min(0)], 0.0)[:, None].expand(rows.here.shape)
        hold_row = hold
        if hold_s2 is not None and share is not None:
            # A small share in something that stands still must not hold a particle, as the mean of two springs would.
            firm = hold_s2.float()[:, None].log1p().expand(-1, share.shape[1], -1)
            largest, which = share.float().topk(min(COPIES, share.shape[2]), dim=-1)
            hold = rows.split(((firm.gather(2, which) * largest).sum(-1) / largest.sum(-1)).expm1())
        if bond_pa is not None:
            stands = given[3] if copies is None else given[3] & (copies[..., 0] == torch.arange(copies[..., 0].numel(), device=x0.device).view(copies.shape[:2]))
            partner = bonded_pairs(given[0].detach(), stands & (given[4] > 0), rows.scene_of, (given[4] * config.particle_volume_m3).pow(1 / 3))
            both = 0.5 * (bond_pa + bond_pa.mT).float()
            number = number.clamp(0, bond_pa.shape[1] - 1)
            nearest = partner.gather(-1, (partner >= 0).int().argmax(-1, keepdim=True))[..., 0]
            strength = both[rows.scene_of[:, None], number, number.flatten()[nearest.clamp_min(0)]] * (nearest >= 0)
        positions, deformation, substeps = _SceneRollout.apply(*given, rowed, config, rows.split(bent), deform, rows.split(velocity), rows.scene_of, strength, partner, hold, hold_row, belongs, copies, still)
        positions, deformation = rows.join(positions), rows.join(deformation) if deform else deformation
    if not deform:
        deformation = None
    elif bent is not None:
        deformation = deformation @ torch.linalg.inv(bent.float())[:, None]
    return {"positions": positions, "deformation": deformation, "substeps": substeps}
