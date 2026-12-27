"""Batched, differentiable MPM in metres, seconds and pascals.

The simulator receives particles, one material per scene, and a scene: gravity,
frame intervals, an optional support plane and moving rigid bodies. It has no notion
of datasets, grippers or hands. The constitutive law and transfers are EMPM's
fixed-corotated elasticity and APIC.

Each quantity is written once per substep, because Warp keeps stale adjoints for
overwritten array elements. Long rollouts are differentiated by replaying one
short segment at a time from states stored at the frame boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import warp as wp

from .equilibrium import _transfer, balancing_stress


@dataclass
class Scene:
    """What acts on the object: B scenes, T frames, G convex parts of rigid bodies.

    A part is the places x with ``normal . x <= offset`` for all K of its planes in its own frame. The parts
    with one ``body_index``, such as those of a hand, share one surface, so contact there counts once.
    Bodies and support follow one contact law and differ in friction and in the force that
    presses the object on.

    What fills the gap between the two parts of a grip is held: it moves with them, in place and in speed,
    until they open.
    """

    intervals_s: torch.Tensor  # (B, T-1)
    gravity: torch.Tensor  # (B, 3)
    plane_point: torch.Tensor  # (B, 3)
    plane_normal: torch.Tensor  # (B, 3); zero when the scene has no support
    body_rotation: torch.Tensor  # (B, T, G, 3, 3), from its own frame to the world
    body_position: torch.Tensor  # (B, T, G, 3)
    body_planes: torch.Tensor  # (B, G, K, 4), outward unit normal and offset; (0, 0, 0, -1) marks an unused body
    body_index: torch.Tensor  # (B, G), from 0
    friction: torch.Tensor  # (B, G), Coulomb coefficient with the object
    force_n: torch.Tensor  # (B, T, G), with which the body is pressed on the object beyond what its motion causes, one value per body
    grip_parts: torch.Tensor  # (B, H, 2), the two parts that close on the object from both sides; -1 marks an unused grip
    grip_half_m: torch.Tensor  # (B, H, 2), half size of their faces along x and y of the first part
    plane_friction: torch.Tensor  # (B,)

    KEYS = ("intervals_s", "gravity", "plane_point", "plane_normal", "plane_friction",
            "body_rotation", "body_position", "body_planes", "body_index", "friction", "force_n", "grip_parts", "grip_half_m")

    def __post_init__(self):
        scenes, frames, bodies, _ = self.body_position.shape
        expected = {
            "intervals_s": (scenes, frames - 1), "gravity": (scenes, 3), "plane_point": (scenes, 3), "plane_normal": (scenes, 3),
            "plane_friction": (scenes,), "body_rotation": (scenes, frames, bodies, 3, 3), "body_position": (scenes, frames, bodies, 3),
            "body_planes": (scenes, bodies, self.body_planes.shape[2], 4), "body_index": (scenes, bodies), "friction": (scenes, bodies), "force_n": (scenes, frames, bodies),
            "grip_parts": (scenes, self.grip_parts.shape[1], 2), "grip_half_m": (scenes, self.grip_parts.shape[1], 2),
        }
        for name, shape in expected.items():
            if tuple(getattr(self, name).shape) != shape:
                raise ValueError(f"Scene {name} must have shape {shape}, got {tuple(getattr(self, name).shape)}")
        if (self.plane_friction < 0).any() or (self.friction < 0).any() or (self.force_n < 0).any():
            raise ValueError("Friction and force must not be negative")
        if not (self.intervals_s > 0).all():
            raise ValueError("Frame intervals must be positive")


@dataclass(frozen=True)
class SceneMPMConfig:
    dx: float = 0.005
    density: float = 2000.0
    cfl: float = 0.3
    substeps_per_frame: int | None = None  # overrides the CFL choice
    margin_m: float = 0.08
    segment_substeps: int = 32
    max_grid_nodes: int = 20_000_000
    particle_volume_m3: float = 0.0025**3  # of a particle whose relative volume is 1; turns forces in newtons into motion
    start_in_equilibrium: bool = False  # the first frame already carries its weight

    def __post_init__(self):
        if min(self.dx, self.density, self.cfl, self.margin_m) <= 0:
            raise ValueError("MPM scales must be positive")
        if self.segment_substeps < 1:
            raise ValueError("A segment needs at least one substep")


ELASTIC = 1.0e20  # a yield stress no material reaches


@wp.func
def skew_vector(m: wp.mat33):
    return wp.vec3(m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1])


@wp.func
def closest_rotation(F: wp.mat33):
    U = wp.mat33()
    V = wp.mat33()
    sigma = wp.vec3()
    wp.svd3(F, U, sigma, V)
    return U * wp.transpose(V)


@wp.func_grad(closest_rotation)
def adj_closest_rotation(F: wp.mat33, adj_ret: wp.mat33):
    # The SVD adjoint divides by differences of singular values, which are zero at
    # rest. The rotation itself only needs their pairwise sums.
    U = wp.mat33()
    V = wp.mat33()
    sigma = wp.vec3()
    wp.svd3(F, U, sigma, V)
    R = U * wp.transpose(V)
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
def spline_slope(fx: wp.vec3):
    return wp.matrix_from_rows(fx - wp.vec3(1.5), -2.0 * (fx - wp.vec3(1.0)), fx - wp.vec3(0.5))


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
    size = wp.sqrt(wp.ddot(shape, shape))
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

    body: wp.array2d(dtype=int)  # which body each part belongs to
    bodies: int
    position: wp.array2d(dtype=wp.vec3)
    rotation: wp.array2d(dtype=wp.mat33)
    linear: wp.array2d(dtype=wp.vec3)
    angular: wp.array2d(dtype=wp.vec3)
    planes: wp.array3d(dtype=wp.vec4)
    friction: wp.array2d(dtype=float)
    push: wp.array2d(dtype=float)  # acceleration that the pressing force gives to what lies on the surface
    holder: wp.array2d(dtype=int)  # the grip that holds each particle, or -1
    grip_position: wp.array2d(dtype=wp.vec3)
    grip_linear: wp.array2d(dtype=wp.vec3)
    grip_angular: wp.array2d(dtype=wp.vec3)
    count: int


@wp.kernel
def particles_to_grid(
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), C: wp.array2d(dtype=wp.mat33), F: wp.array2d(dtype=wp.mat33),
    active: wp.array2d(dtype=int), volume: wp.array2d(dtype=float), initial: wp.array2d(dtype=wp.mat33), mu: wp.array(dtype=float), lam: wp.array(dtype=float),
    step: wp.array(dtype=float), density: wp.array(dtype=float), dx: float,
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float),
):
    b, p = wp.tid()
    if active[b, p] == 0:
        return
    inv_dx = 1.0 / dx
    f = F[b, p]
    J = wp.determinant(f)
    tau = 2.0 * mu[b] * (f - closest_rotation(f)) * wp.transpose(f) + wp.identity(n=3, dtype=float) * (lam[b] * J * (J - 1.0))
    tau = 0.5 * (tau + wp.transpose(tau)) + f * bearable(initial[b, p], mu[b]) * wp.transpose(f)
    base = base_node(x[b, p], inv_dx)
    fx = x[b, p] * inv_dx - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    w = spline(fx)
    dw = spline_slope(fx)
    # Only volumes relative to each other matter: they scale mass and stress alike.
    share = volume[b, p]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                offset = (wp.vec3(float(i), float(j), float(k)) - fx) * dx
                weight = share * w[i, 0] * w[j, 1] * w[k, 2]
                slope = wp.vec3(dw[i, 0] * w[j, 1] * w[k, 2], w[i, 0] * dw[j, 1] * w[k, 2], w[i, 0] * w[j, 1] * dw[k, 2]) * inv_dx * share
                wp.atomic_add(momentum, b, base[0] + i, base[1] + j, base[2] + k,
                              weight * density[b] * (v[b, p] + C[b, p] * offset) - step[b] * (tau * slope))
                wp.atomic_add(mass, b, base[0] + i, base[1] + j, base[2] + k, weight * density[b])


@wp.func
def contact_velocity(v: wp.vec3, surface_v: wp.vec3, n: wp.vec3, friction: float, pressed: float):
    """The contact law: stop approach along n, then apply Coulomb friction. Separation is free.

    ``pressed`` is the force that presses the object on, such as the finger on its other side, as the change of
    velocity it causes. It acts first, so it adds to the normal force and has to be overcome to separate.
    """
    relative = v - surface_v - pressed * n
    vn = wp.dot(relative, n)
    if vn >= 0.0:
        return v - pressed * n
    tangent = relative - vn * n
    speed = wp.length(tangent)
    limit = -friction * vn
    if speed <= limit:
        return surface_v
    return surface_v + tangent * (1.0 - limit / speed)


@wp.func
def pull_contact(v: wp.vec3, surface_v: wp.vec3, n: wp.vec3, friction: float, pressed: float, g: wp.vec3):
    """Transposed Jacobian of ``contact_velocity`` with respect to v."""
    relative = v - surface_v - pressed * n
    vn = wp.dot(relative, n)
    if vn >= 0.0:
        return g
    tangent = relative - vn * n
    speed = wp.length(tangent)
    if speed <= -friction * vn:
        return wp.vec3(0.0)
    along = tangent / speed
    h = g + (friction * vn / speed) * (g - wp.dot(g, along) * along)
    return h - wp.dot(h, n) * n + friction * wp.dot(g, along) * n


@wp.func
def turned(axis: wp.vec3, v: wp.vec3):
    """``v`` rotated about ``axis`` by its length in radians."""
    angle = wp.length(axis)
    n = axis / wp.max(angle, 1.0e-12)
    return v * wp.cos(angle) + wp.cross(n, v) * wp.sin(angle) + n * (wp.dot(n, v) * (1.0 - wp.cos(angle)))


@wp.func
def surface_of(s: Bodies, b: int, q: int, at: wp.vec3, t: float):
    """Outward normal of body q at its face nearest to ``at`` (xyz) and the distance from that face, negative inside."""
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
    normal = turned(t * s.angular[b, q], s.rotation[b, q] * normal)
    return wp.vec4(normal[0], normal[1], normal[2], distance)


@wp.func
def body_velocity(s: Bodies, b: int, q: int, at: wp.vec3, t: float):
    return s.linear[b, q] + wp.cross(s.angular[b, q], at - s.position[b, q] - t * s.linear[b, q])


@wp.func
def nearest_part(s: Bodies, b: int, body: int, at: wp.vec3, t: float):
    """The part of a body whose surface decides at ``at``: the one the place lies deepest in, or is nearest to."""
    found = int(-1)
    distance = float(1.0e9)
    for q in range(s.count):
        if s.body[b, q] == body:
            face = surface_of(s, b, q, at, t)
            if face[3] < distance:
                distance = face[3]
                found = q
    return found


@wp.func
def pressing(s: Bodies, b: int, q: int, face: wp.vec4, dx: float):
    """The push at a node: on the one layer within half a cell of the surface, else 0."""
    return wp.where(wp.abs(face[3]) < 0.5 * dx, s.push[b, q], 0.0)


@wp.func
def after_body(v: wp.vec3, s: Bodies, b: int, body: int, at: wp.vec3, t: float, dx: float, step: float):
    """Velocity of the grid node ``at`` after contact with one body."""
    q = nearest_part(s, b, body, at, t)
    if q < 0:
        return v
    face = surface_of(s, b, q, at, t)
    if face[3] >= 0.5 * dx:  # the grid resolves a surface to half a cell
        return v
    pressed = pressing(s, b, q, face, dx) * step
    return contact_velocity(v, body_velocity(s, b, q, at, t), wp.vec3(face[0], face[1], face[2]), s.friction[b, q], pressed)


@wp.func
def pull_after_body(v: wp.vec3, s: Bodies, b: int, body: int, at: wp.vec3, t: float, dx: float, step: float, g: wp.vec3):
    """Transposed Jacobian of ``after_body`` with respect to v."""
    q = nearest_part(s, b, body, at, t)
    if q < 0:
        return g
    face = surface_of(s, b, q, at, t)
    if face[3] >= 0.5 * dx:
        return g
    pressed = pressing(s, b, q, face, dx) * step
    return pull_contact(v, body_velocity(s, b, q, at, t), wp.vec3(face[0], face[1], face[2]), s.friction[b, q], pressed, g)


@wp.func
def touch(v: wp.vec3, s: Bodies, b: int, at: wp.vec3, t: float, dx: float, step: float):
    """Velocity of the grid node ``at`` after contact with every body: their forces add up."""
    out = v
    for body in range(s.bodies):
        out = after_body(out, s, b, body, at, t, dx, step)
    return out


@wp.func_grad(touch)
def adj_touch(v: wp.vec3, s: Bodies, b: int, at: wp.vec3, t: float, dx: float, step: float, adj_ret: wp.vec3):
    # Written out because Warp does not restore values overwritten inside a run-time loop.
    # The motion of the bodies is given, and where the material touches them is held constant.
    g = adj_ret
    for reverse in range(s.bodies):
        body = s.bodies - 1 - reverse
        before = v
        for earlier in range(body):
            before = after_body(before, s, b, earlier, at, t, dx, step)
        g = pull_after_body(before, s, b, body, at, t, dx, step, g)
    wp.adjoint[v] += g


@wp.kernel
def mark_held(x: wp.array2d(dtype=wp.vec3), active: wp.array2d(dtype=int), s: Bodies, dx: float, held: wp.array4d(dtype=int)):
    """Write the grip, counted from 1, on every node that moves a particle it holds, so that place and stretch agree."""
    b, p = wp.tid()
    if active[b, p] == 0 or s.holder[b, p] < 0:
        return
    base = base_node(x[b, p], 1.0 / dx)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                wp.atomic_max(held, b, base[0] + i, base[1] + j, base[2] + k, s.holder[b, p] + 1)


@wp.kernel
def update_grid(
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float),
    gravity: wp.array(dtype=wp.vec3), plane_point: wp.array(dtype=wp.vec3), plane_normal: wp.array(dtype=wp.vec3),
    s: Bodies, step: wp.array(dtype=float), substep: int, dx: float, density: wp.array(dtype=float),
    plane_friction: wp.array(dtype=float), held: wp.array4d(dtype=int),
    velocity: wp.array4d(dtype=wp.vec3),
):
    b, i, j, k = wp.tid()
    m = mass[b, i, j, k]
    if m <= 1.0e-12 * density[b]:
        return
    node = wp.vec3(float(i), float(j), float(k)) * dx
    if held[b, i, j, k] > 0:
        # Averaging held with free material here would let the object creep out of the grip.
        grip = held[b, i, j, k] - 1
        now = s.grip_position[b, grip] + float(substep) * step[b] * s.grip_linear[b, grip]
        velocity[b, i, j, k] = s.grip_linear[b, grip] + wp.cross(s.grip_angular[b, grip], node - now)
        return
    free = momentum[b, i, j, k] / m + step[b] * gravity[b]
    moved = touch(free, s, b, node, float(substep) * step[b], dx, step[b])
    if wp.length_sq(plane_normal[b]) > 0.5 and wp.dot(node - plane_point[b], plane_normal[b]) <= 0.0:
        velocity[b, i, j, k] = contact_velocity(moved, wp.vec3(0.0), plane_normal[b], plane_friction[b], 0.0)
    else:
        velocity[b, i, j, k] = moved


@wp.kernel
def grid_to_particles(
    x: wp.array2d(dtype=wp.vec3), F: wp.array2d(dtype=wp.mat33), active: wp.array2d(dtype=int),
    velocity: wp.array4d(dtype=wp.vec3), step: wp.array(dtype=float), mu: wp.array(dtype=float), yield_stress: wp.array(dtype=float), viscosity: wp.array(dtype=float), dx: float, upper: wp.vec3,
    s: Bodies, substep: int,
    x_out: wp.array2d(dtype=wp.vec3), v_out: wp.array2d(dtype=wp.vec3),
    C_out: wp.array2d(dtype=wp.mat33), F_out: wp.array2d(dtype=wp.mat33),
):
    b, p = wp.tid()
    if active[b, p] == 0:
        x_out[b, p] = x[b, p]
        F_out[b, p] = F[b, p]
        return
    inv_dx = 1.0 / dx
    base = base_node(x[b, p], inv_dx)
    fx = x[b, p] * inv_dx - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    w = spline(fx)
    dw = spline_slope(fx)
    new_v = wp.vec3(0.0)
    new_C = wp.mat33(0.0)
    grad_v = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                weight = w[i, 0] * w[j, 1] * w[k, 2]
                slope = wp.vec3(dw[i, 0] * w[j, 1] * w[k, 2], w[i, 0] * dw[j, 1] * w[k, 2], w[i, 0] * w[j, 1] * dw[k, 2]) * inv_dx
                g = velocity[b, base[0] + i, base[1] + j, base[2] + k]
                new_v = new_v + weight * g
                new_C = new_C + wp.outer(g, wp.vec3(float(i), float(j), float(k)) - fx) * (4.0 * inv_dx * weight)
                grad_v = grad_v + wp.outer(g, slope)
    if s.holder[b, p] >= 0:
        # Held: it moves with the grip. It still stretches with the grid, or it could not pull its surroundings.
        grip = s.holder[b, p]
        turning = s.grip_angular[b, grip]
        turn = wp.quat_to_matrix(wp.quat_from_axis_angle(wp.normalize(turning), wp.length(turning) * step[b]))
        now = s.grip_position[b, grip] + float(substep) * step[b] * s.grip_linear[b, grip]
        arm = turn * (x[b, p] - now)
        x_out[b, p] = now + step[b] * s.grip_linear[b, grip] + arm
        v_out[b, p] = s.grip_linear[b, grip] + wp.cross(turning, arm)
        C_out[b, p] = wp.skew(turning)
    else:
        moved = x[b, p] + step[b] * new_v
        x_out[b, p] = wp.vec3(
            wp.clamp(moved[0], 2.0 * dx, upper[0]), wp.clamp(moved[1], 2.0 * dx, upper[1]), wp.clamp(moved[2], 2.0 * dx, upper[2]))
        v_out[b, p] = new_v
        C_out[b, p] = new_C
    stretched = (wp.identity(n=3, dtype=float) + step[b] * grad_v) * F[b, p]
    if yield_stress[b] < ELASTIC:
        F_out[b, p] = yielded(stretched, closest_rotation(stretched), mu[b], yield_stress[b], viscosity[b], step[b])
    else:
        F_out[b, p] = stretched


def rotation_vector(turn: torch.Tensor) -> torch.Tensor:
    """Axis times angle of rotation matrices (..., 3, 3)."""
    sine = 0.5 * torch.stack((turn[..., 2, 1] - turn[..., 1, 2], turn[..., 0, 2] - turn[..., 2, 0], turn[..., 1, 0] - turn[..., 0, 1]), -1)
    size = sine.norm(dim=-1)
    angle = torch.atan2(size, 0.5 * (turn.diagonal(dim1=-2, dim2=-1).sum(-1) - 1))
    return sine * (angle / size.clamp_min(1e-12))[..., None]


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


class _Rollout:
    """One batch of scenes prepared for stepping, with buffers reused between segments."""

    def __init__(self, scene: Scene, x0: torch.Tensor, active: torch.Tensor, volume: torch.Tensor, yield_stress: torch.Tensor, viscosity: torch.Tensor, density: torch.Tensor, config: SceneMPMConfig):
        wp.init()
        self.config, self.scene = config, scene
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
        self.initial = wp.zeros((self.batch, self.count), dtype=wp.mat33, device=self.device)
        self.gravity = vec(scene.gravity)
        self.yield_stress = wp.from_torch(yield_stress.float().clamp(max=ELASTIC).contiguous(), dtype=wp.float32)
        self.viscosity = wp.from_torch(viscosity.float().contiguous(), dtype=wp.float32)
        self.plane_friction = wp.from_torch(scene.plane_friction.float().contiguous(), dtype=wp.float32)
        self.density_values, self.density = density, wp.from_torch(density.float().contiguous(), dtype=wp.float32)
        self.plane_point, self.plane_normal = vec(scene.plane_point - self.origin), vec(scene.plane_normal)
        self.scratch = None
        self.taped = None
        self.holders = {}
        self.thickness = torch.zeros(self.batch, scene.grip_parts.shape[1], device=x0.device)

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
        out.friction = vec(scene.friction[:, near], wp.float32)
        out.push = vec(self._push(frame, x, near, now, first[:, near] - self.origin[:, None]), wp.float32)
        out.count = len(near)
        out.body = wp.from_torch(scene.body_index[:, near].int().contiguous(), dtype=wp.int32)
        out.bodies = int(scene.body_index[:, near].max()) + 1 if len(near) else 0
        if frame not in self.holders:  # the backward pass meets the same frames again
            self.holders[frame] = self._hold(frame, x)
        out.holder = wp.from_torch(self.holders[frame].contiguous(), dtype=wp.int32)
        turn, middle, _ = self._grips(frame)
        next_turn, next_middle, _ = self._grips(frame + 1)
        out.grip_position, out.grip_linear = vec(middle, wp.vec3), vec((next_middle - middle) / interval, wp.vec3)
        out.grip_angular = vec(rotation_vector(next_turn @ turn.mT) / interval, wp.vec3)
        return out

    def _grips(self, frame):
        """Rotation (B, H, 3, 3), middle (B, H, 3) and gap (B, H) between the two parts of every grip."""
        scene = self.scene
        parts = scene.grip_parts.long().clamp_min(0)
        scenes = torch.arange(self.batch, device=parts.device)[:, None]
        one, other = (scene.body_position[:, frame][scenes, parts[..., side]] for side in (0, 1))
        return scene.body_rotation[:, frame][scenes, parts[..., 0]], 0.5 * (one + other) - self.origin[:, None], (one - other).norm(dim=-1)

    def _hold(self, frame, x):
        """Which grip holds each particle during this frame (B, N), or -1.

        The grid places a surface to half a cell, here one on either side. A grip takes what lies that near to the gap between its
        parts, once this fills the gap, and lets go when the gap has become wider than that again.
        """
        scene, reach = self.scene, 0.5 * self.config.dx
        rotation, middle, gap = self._grips(frame)
        holder = torch.full(x.shape[:2], -1, dtype=torch.int32, device=x.device)
        for grip in range(gap.shape[1]):
            local = torch.einsum("bij,bni->bnj", rotation[:, grip], x - middle[:, grip, None])
            half = torch.cat((scene.grip_half_m[:, grip], 0.5 * gap[:, grip, None]), 1)
            near = ((local.abs() - half[:, None]).clamp_min(0).norm(dim=-1) <= reach) & self.active_mask
            depth = local[..., 2]
            thickness = (depth.masked_fill(~near, -torch.inf).amax(1) - depth.masked_fill(~near, torch.inf).amin(1)).minimum(gap[:, grip])
            before = self.holders[frame - 1] == grip if frame else torch.zeros_like(near)
            holding = before.any(1)
            self.thickness[:, grip] = torch.where(holding, self.thickness[:, grip], thickness)
            closed = (self.thickness[:, grip] + 2 * reach >= gap[:, grip]) & (scene.grip_parts[:, grip, 0] >= 0)
            held = torch.where(holding[:, None], before, near) & closed[:, None]
            holder = torch.where(held & (holder < 0), grip, holder)
        return holder.int()

    def _push(self, frame, x, near, rotation, position):
        """The pressing force of each body over the mass on its surface (B, G): little contact is pressed hard."""
        scene, dx = self.scene, self.config.dx
        force = scene.force_n[:, frame, near]
        if not (force > 0).any():
            return force
        owner = torch.arange(self.batch, device=x.device)[:, None].expand(x.shape[:2])[self.active_mask]
        nodes, weight, _ = _transfer(x[self.active_mask].double(), dx)
        weight = weight.float() * (wp.to_torch(self.volume)[self.active_mask] * self.density_values[owner])[:, None]
        size = torch.tensor(self.shape, device=x.device)
        flat = ((owner[:, None] * size[0] + nodes[..., 0]) * size[1] + nodes[..., 1]) * size[2] + nodes[..., 2]
        ids, inverse = torch.unique(flat, return_inverse=True)
        mass = torch.zeros(len(ids), device=x.device).index_add_(0, inverse.flatten(), weight.flatten()) * self.config.particle_volume_m3
        owner = ids // size.prod()
        place = torch.stack((ids // (size[1] * size[2]) % size[0], ids // size[2] % size[1], ids % size[2]), 1) * dx
        planes, index = scene.body_planes[:, near].float(), scene.body_index[:, near].long()
        bodies = int(index.max()) + 1
        on_surface = torch.zeros(self.batch, bodies, device=x.device)
        for part in torch.arange(len(ids), device=x.device).split(4096):
            b = owner[part]
            local = torch.einsum("ngji,ngj->ngi", rotation[b].float(), (place[part][:, None] - position[b]).float())
            distance = (torch.einsum("ngki,ngi->ngk", planes[b][..., :3], local) - planes[b][..., 3]).amax(-1)
            # As in after_body: the part with the nearest surface decides for its body.
            per_body = distance.new_full((len(part), bodies), torch.inf).scatter_reduce(1, index[b], distance, "amin")
            decides = distance <= per_body.gather(1, index[b])
            touched = decides & (distance.abs() < 0.5 * dx)
            on_surface.index_put_((b[:, None].expand_as(index[b]), index[b]), touched * mass[part][:, None], accumulate=True)
        held = on_surface.gather(1, index)
        return torch.where(held > 0, force / held.clamp_min(1e-12), 0.0)

    def balance(self, x, volume):
        """Set the stress with which the first frame rests on its support and on the bodies that touch it."""
        scene, dx = self.scene, self.config.dx
        nodes = torch.stack(torch.meshgrid(*(torch.arange(n, device=x.device) for n in self.shape), indexing="ij"), -1) * dx
        fixed = torch.zeros((self.batch, *self.shape), dtype=torch.bool, device=x.device)
        supported = torch.zeros_like(fixed)
        for b in range(self.batch):
            world = nodes + self.origin[b]
            normal = scene.plane_normal[b]
            if normal.norm() > 0.5:
                supported[b] = ((world - scene.plane_point[b]) * normal).sum(-1) <= 0
            for body in range(scene.friction.shape[1]):
                local = (world - scene.body_position[b, 0, body]) @ scene.body_rotation[b, 0, body]
                planes = scene.body_planes[b, body]
                fixed[b] |= (local @ planes[:, :3].T - planes[:, 3]).amax(-1) < 0.5 * dx  # as in touch
        stress, self.balance_report = balancing_stress(
            x, self.active_mask, volume, scene.gravity, 1.0, dx, self.shape,
            fixed=fixed, supported=supported, normal=scene.plane_normal)
        self.initial = wp.from_torch((stress * self.density_values[:, None, None, None]).contiguous(), dtype=wp.mat33)

    def _grids(self, grad):
        make = lambda dtype: wp.zeros((self.batch, *self.shape), dtype=dtype, device=self.device, requires_grad=grad)
        return make(wp.vec3), make(wp.float32), make(wp.vec3), wp.zeros((self.batch, *self.shape), dtype=wp.int32, device=self.device)

    def step(self, before, after, grids, material, step, bodies, substep):
        c, momentum, mass, velocity, held = self.config, *grids
        wp.launch(mark_held, dim=(self.batch, self.count), device=self.device, inputs=[before.x, self.active, bodies, c.dx], outputs=[held])
        wp.launch(particles_to_grid, dim=(self.batch, self.count), device=self.device, inputs=[
            before.x, before.v, before.C, before.F, self.active, self.volume, self.initial, *material, step, self.density, c.dx], outputs=[momentum, mass])
        wp.launch(update_grid, dim=(self.batch, *self.shape), device=self.device, inputs=[
            momentum, mass, self.gravity, self.plane_point, self.plane_normal, bodies, step, substep, c.dx, self.density,
            self.plane_friction, held], outputs=[velocity])
        wp.launch(grid_to_particles, dim=(self.batch, self.count), device=self.device, inputs=[
            before.x, before.F, self.active, velocity, step, material[0], self.yield_stress, self.viscosity, c.dx, self.upper,
            bodies, substep], outputs=[after.x, after.v, after.C, after.F])

    def advance(self, values, material, step, bodies, start, stop, keep_every=None):
        """Forward only. Returns the final state, or the states before every ``keep_every`` substeps."""
        if self.scratch is None:
            self.scratch = (_State(self.batch, self.count, self.device, False), _State(self.batch, self.count, self.device, False), self._grids(False))
        now, following, grids = self.scratch
        now.load(values)
        kept = []
        for substep in range(start, stop):
            if keep_every and (substep - start) % keep_every == 0:
                kept.append((substep, now.read()))
            for grid in grids:
                grid.zero_()
            self.step(now, following, grids, material, step, bodies, substep)
            now, following = following, now
        return kept if keep_every else now.read()

    def differentiate(self, values, adjoint, mu, lam, step, bodies, start, stop):
        """Replay substeps on a tape and pull ``adjoint`` back to the state before ``start``."""
        length = stop - start
        if self.taped is None:
            n = self.config.segment_substeps
            self.taped = ([_State(self.batch, self.count, self.device, True) for _ in range(n + 1)], [self._grids(True) for _ in range(n)])
        states, grids = self.taped
        mu = wp.from_torch(mu.clone().contiguous(), dtype=wp.float32, requires_grad=True)
        lam = wp.from_torch(lam.clone().contiguous(), dtype=wp.float32, requires_grad=True)
        for state in states:
            for name, _ in _State.SHAPES:
                getattr(state, name).zero_()
                getattr(state, name).grad.zero_()
        for grid in grids:
            for array in grid:
                array.zero_()
                if array.requires_grad:
                    array.grad.zero_()
        states[0].load(values)
        tape = wp.Tape()
        with tape:
            for index in range(length):
                self.step(states[index], states[index + 1], grids[index], (mu, lam), step, bodies, start + index)
        seeds = {getattr(states[length], name): wp.from_torch(value.contiguous(), dtype=dtype)
                 for (name, dtype), value in zip(_State.SHAPES, adjoint)}
        tape.backward(grads=seeds)
        return states[0].adjoint(), wp.to_torch(mu.grad).clone(), wp.to_torch(lam.grad).clone()


class _SceneRollout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0, mu, lam, active, volume, yield_stress, viscosity, density, scene, config, bent):
        run = _Rollout(scene, x0, active, volume, yield_stress, viscosity, density, config)
        batch, count = x0.shape[:2]
        identity = torch.eye(3, device=x0.device).expand(batch, count, 3, 3)
        start = identity if bent is None else bent.float()
        state = ((x0 - run.origin[:, None]).contiguous(), torch.zeros_like(x0), torch.zeros_like(identity).contiguous(), start.contiguous())
        material = tuple(wp.from_torch(v.contiguous(), dtype=wp.float32) for v in (mu, lam))
        limit = config.cfl * config.dx / float(wave_speed(mu, lam, density).max())
        if config.start_in_equilibrium:
            run.balance(state[0], volume)
        states, substeps = [state], []
        for frame in range(scene.intervals_s.shape[1]):
            steps = config.substeps_per_frame or int(math.ceil(float(scene.intervals_s[:, frame].max()) / limit))
            step = wp.from_torch((scene.intervals_s[:, frame] / steps).contiguous().float(), dtype=wp.float32)
            state = run.advance(state, material, step, run.bodies(frame, state[0]), 0, steps)
            states.append(state)
            substeps.append(steps)
        run.scratch = None
        ctx.run, ctx.states, ctx.substeps = run, states, substeps
        ctx.save_for_backward(mu, lam)
        ctx.set_materialize_grads(False)
        positions = torch.stack([s[0] for s in states], 1) + run.origin[:, None, None]
        return positions, torch.stack([s[3] for s in states], 1), torch.tensor(substeps)

    @staticmethod
    def backward(ctx, grad_x, grad_F, _substeps):
        run, (mu, lam) = ctx.run, ctx.saved_tensors
        zeros = tuple(torch.zeros_like(value) for value in ctx.states[0])
        grad_mu, grad_lam = torch.zeros_like(mu), torch.zeros_like(lam)
        adjoint = zeros

        def add_output(adjoint, frame):
            x = adjoint[0] if grad_x is None else adjoint[0] + grad_x[:, frame]
            F = adjoint[3] if grad_F is None else adjoint[3] + grad_F[:, frame]
            return x, adjoint[1], adjoint[2], F

        material = tuple(wp.from_torch(v.contiguous(), dtype=wp.float32) for v in (mu, lam))
        for frame in reversed(range(len(ctx.substeps))):
            adjoint = add_output(adjoint, frame + 1)
            steps, length = ctx.substeps[frame], run.config.segment_substeps
            step = wp.from_torch((run.scene.intervals_s[:, frame] / steps).contiguous().float(), dtype=wp.float32)
            bodies = run.bodies(frame, ctx.states[frame][0])
            for start, values in reversed(run.advance(ctx.states[frame], material, step, bodies, 0, steps, keep_every=length)):
                adjoint, d_mu, d_lam = run.differentiate(values, adjoint, mu, lam, step, bodies, start, min(start + length, steps))
                grad_mu += d_mu
                grad_lam += d_lam
        adjoint = add_output(adjoint, 0)
        run.scratch = run.taped = None
        ctx.states = None
        if not all(torch.isfinite(v).all() for v in (grad_mu, grad_lam, adjoint[0])):
            raise FloatingPointError("Simulator gradient is not finite")
        return adjoint[0], grad_mu, grad_lam, None, None, None, None, None, None, None, None


def simulate(x0, E_pa, nu, scene: Scene, config: SceneMPMConfig = SceneMPMConfig(), active=None, volume=None, yield_stress_pa=None, viscosity_pa_s=None, density=None, bent=None):
    """Roll B scenes of N particles forward.

    Returns positions (B, T, N, 3) and deformation gradients (B, T, N, 3, 3), both
    differentiable in ``x0``, ``E_pa`` and ``nu``.
    ``volume`` (B, N) is the relative volume of each particle, equal by default.
    ``yield_stress_pa`` (B,) is where the material stops springing back, as in dough; infinite, the default, is elastic.
    ``viscosity_pa_s`` (B,) resists the flow beyond it, 0 by default.
    ``density`` (B,) in kg/m3 is ``config.density`` by default.
    ``bent`` (B, N, 3, 3) is the deformation from the natural shape to the first frame, none by default.
    The returned deformation starts from the first frame and is the elastic part only.
    """
    if x0.ndim != 3 or E_pa.shape != (len(x0),) or nu.shape != (len(x0),):
        raise ValueError("Expected x0 (B, N, 3) with one E and nu per scene")
    if len(scene.gravity) != len(x0):
        raise ValueError("Scene and particle batch sizes differ")
    active = torch.ones(x0.shape[:2], dtype=torch.bool, device=x0.device) if active is None else active
    volume = torch.ones(x0.shape[:2], device=x0.device) if volume is None else volume.detach()
    if volume.shape != x0.shape[:2] or not (volume > 0).all():
        raise ValueError("Expected one positive relative volume per particle")
    yield_stress = torch.full_like(E_pa, torch.inf) if yield_stress_pa is None else yield_stress_pa.detach()
    if yield_stress.shape != E_pa.shape or not (yield_stress >= 0).all():
        raise ValueError("Expected one non-negative yield stress per scene")
    viscosity = torch.zeros_like(E_pa) if viscosity_pa_s is None else viscosity_pa_s.detach()
    if viscosity.shape != E_pa.shape or not (viscosity >= 0).all():
        raise ValueError("Expected one non-negative viscosity per scene")
    E_pa, nu = E_pa.float(), nu.float()
    mu = E_pa / (2 * (1 + nu))
    lam = E_pa * nu / ((1 + nu) * (1 - 2 * nu))
    density = torch.full_like(E_pa, config.density) if density is None else density.detach().float()
    if density.shape != E_pa.shape or not (density > 0).all():
        raise ValueError("Expected one positive density per scene")
    positions, deformation, substeps = _SceneRollout.apply(x0.float(), mu, lam, active, volume, yield_stress, viscosity, density, scene, config, bent)
    if bent is not None:
        deformation = deformation @ torch.linalg.inv(bent.float())[:, None]
    return {"positions": positions, "deformation": deformation, "substeps": substeps}
