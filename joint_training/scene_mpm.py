"""Batched, differentiable MPM in metres, seconds and pascals.

The simulator receives particles, one material per scene, and a scene: gravity,
frame intervals, an optional support plane and moving surfaces. It has no notion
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

from .equilibrium import balancing_stress

FACE, SPHERE, GRIP, UNUSED = 0, 1, 2, -1


@dataclass
class Scene:
    """What acts on the object. B scenes, T frames, S surfaces; faces 2i and 2i+1 oppose each other."""

    intervals_s: torch.Tensor  # (B, T-1)
    gravity: torch.Tensor  # (B, 3)
    plane_point: torch.Tensor  # (B, 3)
    plane_normal: torch.Tensor  # (B, 3); zero when the scene has no support
    center: torch.Tensor  # (B, T, S, 3)
    half_u: torch.Tensor  # (B, T, S, 3); half edges of a face, unused for spheres
    half_v: torch.Tensor  # (B, T, S, 3)
    normal: torch.Tensor  # (B, T, S, 3); towards the opposing face
    radius: torch.Tensor  # (B, S); sphere or grip radius, or lateral tolerance of a face
    kind: torch.Tensor  # (B, S); faces and spheres push and rub, what is within a grip's radius at the start stays with it
    friction: torch.Tensor  # (B, S); of faces and spheres
    plane_friction: torch.Tensor  # (B,)
    held: torch.Tensor | None = None  # (B, T, S//2) grasp labels, training only

    KEYS = ("intervals_s", "gravity", "plane_point", "plane_normal", "center", "half_u", "half_v", "normal", "radius", "kind",
            "friction", "plane_friction")

    def __post_init__(self):
        scenes, frames, surfaces, _ = self.center.shape
        expected = {
            "intervals_s": (scenes, frames - 1), "gravity": (scenes, 3), "plane_point": (scenes, 3),
            "plane_normal": (scenes, 3), "half_u": (scenes, frames, surfaces, 3), "half_v": (scenes, frames, surfaces, 3),
            "normal": (scenes, frames, surfaces, 3), "radius": (scenes, surfaces), "kind": (scenes, surfaces),
            "friction": (scenes, surfaces), "plane_friction": (scenes,),
        }
        for name, shape in expected.items():
            if tuple(getattr(self, name).shape) != shape:
                raise ValueError(f"Scene {name} must have shape {shape}, got {tuple(getattr(self, name).shape)}")
        if min(self.plane_friction.tolist() + self.friction.flatten().tolist()) < 0:
            raise ValueError("Friction must not be negative")
        if not (self.intervals_s > 0).all():
            raise ValueError("Frame intervals must be positive")
        if self.held is not None and tuple(self.held.shape) != (scenes, frames, surfaces // 2):
            raise ValueError("Held needs one flag per scene, frame and face pair")


@dataclass(frozen=True)
class SceneMPMConfig:
    dx: float = 0.005
    density: float = 2000.0
    cfl: float = 0.3
    substeps_per_frame: int | None = None  # overrides the CFL choice
    margin_m: float = 0.08
    segment_substeps: int = 32
    max_grid_nodes: int = 20_000_000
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
class Surfaces:
    """Surfaces over one frame interval: value at its start and change per second."""

    center: wp.array2d(dtype=wp.vec3)
    half_u: wp.array2d(dtype=wp.vec3)
    half_v: wp.array2d(dtype=wp.vec3)
    normal: wp.array2d(dtype=wp.vec3)
    d_center: wp.array2d(dtype=wp.vec3)
    d_half_u: wp.array2d(dtype=wp.vec3)
    d_half_v: wp.array2d(dtype=wp.vec3)
    d_normal: wp.array2d(dtype=wp.vec3)
    radius: wp.array2d(dtype=float)
    friction: wp.array2d(dtype=float)
    kind: wp.array2d(dtype=int)
    grasped: wp.array2d(dtype=int)
    count: int


@wp.kernel
def particles_to_grid(
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), C: wp.array2d(dtype=wp.mat33), F: wp.array2d(dtype=wp.mat33),
    active: wp.array2d(dtype=int), volume: wp.array2d(dtype=float), initial: wp.array2d(dtype=wp.mat33), mu: wp.array(dtype=float), lam: wp.array(dtype=float),
    step: wp.array(dtype=float), density: wp.array(dtype=float), dx: float,
    holder: wp.array2d(dtype=int), s: Surfaces,
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float), held: wp.array4d(dtype=wp.vec4),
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
                if holder[b, p] >= 0:
                    hand = s.d_center[b, holder[b, p]] * (weight * density[b])
                    wp.atomic_add(held, b, base[0] + i, base[1] + j, base[2] + k, wp.vec4(hand[0], hand[1], hand[2], weight * density[b]))


@wp.func
def contact_velocity(v: wp.vec3, surface_v: wp.vec3, n: wp.vec3, friction: float):
    """Stop approach along n, then apply Coulomb friction. Separation is free."""
    relative = v - surface_v
    vn = wp.dot(relative, n)
    if vn >= 0.0:
        return v
    tangent = relative - vn * n
    speed = wp.length(tangent)
    limit = -friction * vn
    if speed <= limit:
        return surface_v
    return surface_v + tangent * (1.0 - limit / speed)


@wp.func
def face_coordinates(s: Surfaces, b: int, k: int, node: wp.vec3, t: float):
    """Return (height above the face, a, b) with |a|,|b| <= 1 inside it; height is 1e9 when outside laterally."""
    n = wp.normalize(s.normal[b, k] + t * s.d_normal[b, k])
    u = s.half_u[b, k] + t * s.d_half_u[b, k]
    v = s.half_v[b, k] + t * s.d_half_v[b, k]
    d = node - s.center[b, k] - t * s.d_center[b, k]
    lu = wp.length(u)
    lv = wp.length(v)
    pu = wp.dot(d, u) / lu
    pv = wp.dot(d, v) / lv
    if wp.abs(pu) > lu + s.radius[b, k] or wp.abs(pv) > lv + s.radius[b, k]:
        return wp.vec3(1.0e9, 0.0, 0.0)
    return wp.vec3(wp.dot(d, n), pu / lu, pv / lv)


@wp.func
def face_velocity(s: Surfaces, b: int, k: int, at: wp.vec3):
    return s.d_center[b, k] + at[1] * s.d_half_u[b, k] + at[2] * s.d_half_v[b, k]


@wp.func
def surface_contact(v: wp.vec3, s: Surfaces, b: int, q: int, node: wp.vec3, t: float, dx: float):
    if s.kind[b, q] == 0:
        at = face_coordinates(s, b, q, node, t)
        if at[0] <= 0.0 and at[0] >= -2.0 * dx:
            return contact_velocity(v, face_velocity(s, b, q, at), wp.normalize(s.normal[b, q] + t * s.d_normal[b, q]), s.friction[b, q])
    elif s.kind[b, q] == 1:
        d = node - s.center[b, q] - t * s.d_center[b, q]
        if wp.length(d) <= s.radius[b, q]:
            return contact_velocity(v, s.d_center[b, q], wp.normalize(d), s.friction[b, q])
    return v


@wp.func
def pull_contact(v: wp.vec3, surface_v: wp.vec3, n: wp.vec3, friction: float, g: wp.vec3):
    """Transposed Jacobian of ``contact_velocity`` with respect to v."""
    relative = v - surface_v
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
def pull_surface_contact(v: wp.vec3, s: Surfaces, b: int, q: int, node: wp.vec3, t: float, dx: float, g: wp.vec3):
    if s.kind[b, q] == 0:
        at = face_coordinates(s, b, q, node, t)
        if at[0] <= 0.0 and at[0] >= -2.0 * dx:
            return pull_contact(v, face_velocity(s, b, q, at), wp.normalize(s.normal[b, q] + t * s.d_normal[b, q]), s.friction[b, q], g)
    elif s.kind[b, q] == 1:
        d = node - s.center[b, q] - t * s.d_center[b, q]
        if wp.length(d) <= s.radius[b, q]:
            return pull_contact(v, s.d_center[b, q], wp.normalize(d), s.friction[b, q], g)
    return g


@wp.func
def held_between(s: Surfaces, b: int, pair: int, node: wp.vec3, t: float, dx: float):
    """Velocity (xyz) and 1 when the node lies between two faces that hold the object, else zeros.

    Faces closer than two cells hold a layer of two cells, the least the grid can carry.
    """
    if s.grasped[b, pair] == 1:
        left = face_coordinates(s, b, 2 * pair, node, t)
        right = face_coordinates(s, b, 2 * pair + 1, node, t)
        beyond = -wp.max(dx - 0.5 * (left[0] + right[0]), 0.0)
        if left[0] >= beyond and right[0] >= beyond and left[0] < 1.0e8 and right[0] < 1.0e8:
            blend = wp.clamp(left[0] / wp.max(left[0] + right[0], 1.0e-9), 0.0, 1.0)
            v = face_velocity(s, b, 2 * pair, left) * (1.0 - blend) + face_velocity(s, b, 2 * pair + 1, right) * blend
            return wp.vec4(v[0], v[1], v[2], 1.0)
    return wp.vec4(0.0, 0.0, 0.0, 0.0)


@wp.func
def apply_surfaces(v: wp.vec3, s: Surfaces, b: int, node: wp.vec3, t: float, dx: float):
    out = v
    for q in range(s.count):
        out = surface_contact(out, s, b, q, node, t, dx)
    for pair in range(s.count // 2):
        # Material held between two facing surfaces moves with both, so it cannot turn in the grip.
        held = held_between(s, b, pair, node, t, dx)
        if held[3] > 0.0:
            out = wp.vec3(held[0], held[1], held[2])
    return out


@wp.func_grad(apply_surfaces)
def adj_apply_surfaces(v: wp.vec3, s: Surfaces, b: int, node: wp.vec3, t: float, dx: float, adj_ret: wp.vec3):
    # Warp does not restore values overwritten inside a run-time loop, so the chain
    # over surfaces is pulled back here, recomputing the velocity each one received.
    g = adj_ret
    for pair in range(s.count // 2):
        held = held_between(s, b, pair, node, t, dx)
        if held[3] > 0.0:
            g = wp.vec3(0.0)
    for reverse in range(s.count):
        q = s.count - 1 - reverse
        before = v
        for earlier in range(q):
            before = surface_contact(before, s, b, earlier, node, t, dx)
        g = pull_surface_contact(before, s, b, q, node, t, dx, g)
    wp.adjoint[v] += g


@wp.kernel
def update_grid(
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float), held: wp.array4d(dtype=wp.vec4),
    gravity: wp.array(dtype=wp.vec3), plane_point: wp.array(dtype=wp.vec3), plane_normal: wp.array(dtype=wp.vec3),
    s: Surfaces, step: wp.array(dtype=float), substep: int, dx: float, density: wp.array(dtype=float),
    plane_friction: wp.array(dtype=float),
    velocity: wp.array4d(dtype=wp.vec3),
):
    b, i, j, k = wp.tid()
    m = mass[b, i, j, k]
    if m <= 1.0e-12 * density[b]:
        return
    node = wp.vec3(float(i), float(j), float(k)) * dx
    free = momentum[b, i, j, k] / m + step[b] * gravity[b]
    touched = apply_surfaces(free, s, b, node, float(substep) * step[b], dx)
    h = held[b, i, j, k]
    if h[3] > 0.5 * m:  # mostly held material: the node belongs to the hand
        touched = wp.vec3(h[0], h[1], h[2]) / h[3]
    if wp.length_sq(plane_normal[b]) > 0.5 and wp.dot(node - plane_point[b], plane_normal[b]) <= 0.0:
        velocity[b, i, j, k] = contact_velocity(touched, wp.vec3(0.0), plane_normal[b], plane_friction[b])
    else:
        velocity[b, i, j, k] = touched


@wp.kernel
def grid_to_particles(
    x: wp.array2d(dtype=wp.vec3), F: wp.array2d(dtype=wp.mat33), active: wp.array2d(dtype=int),
    holder: wp.array2d(dtype=int), s: Surfaces, velocity: wp.array4d(dtype=wp.vec3), step: wp.array(dtype=float), mu: wp.array(dtype=float), yield_stress: wp.array(dtype=float), viscosity: wp.array(dtype=float), dx: float, upper: wp.vec3,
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
    if holder[b, p] >= 0:  # a held particle moves exactly with its grip and pulls the rest through the grid
        new_v = s.d_center[b, holder[b, p]]
        new_C = wp.mat33(0.0)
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


def wave_speed(mu: torch.Tensor, lam: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
    return ((lam + 2 * mu) / density).sqrt()


def _masked_quantile(values: torch.Tensor, mask: torch.Tensor, q: float) -> torch.Tensor:
    ordered = values.masked_fill(~mask, torch.inf).sort(dim=-1).values
    rank = q * (mask.sum(-1) - 1).clamp_min(0)
    low = rank.floor().long()[..., None]
    high = (low + 1).minimum((mask.sum(-1) - 1).clamp_min(0)[..., None])
    a, b = ordered.gather(-1, low)[..., 0], ordered.gather(-1, high)[..., 0]
    return a + (b - a) * (rank - rank.floor())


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
        used = (scene.kind != UNUSED)[:, None, :, None]
        reach = scene.half_u.abs() + scene.half_v.abs()
        big = torch.tensor(torch.inf, device=x0.device)
        first = torch.where(active[..., None], x0, big).amin(1)
        last = torch.where(active[..., None], x0, -big).amax(1)
        if scene.center.shape[2]:
            first = first.minimum(torch.where(used, scene.center - reach, big).amin((1, 2)))
            last = last.maximum(torch.where(used, scene.center + reach, -big).amax((1, 2)))
        fall = self._fall(x0, active)
        first, last = first.minimum(first + fall), last.maximum(last + fall)
        self.origin = first - config.margin_m
        size = (last - first).amax(0) + 2 * config.margin_m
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
        self.holder_index = self._holders(x0, active)
        self.holder = wp.from_torch(self.holder_index.int().contiguous(), dtype=wp.int32)
        self.density_values, self.density = density, wp.from_torch(density.float().contiguous(), dtype=wp.float32)
        self.plane_point, self.plane_normal = vec(scene.plane_point - self.origin), vec(scene.plane_normal)
        self.scratch = None
        self.taped = None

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

    def _holders(self, x0, active):
        """The nearest grip that touches each particle in the first frame, or -1: (B, N)."""
        scene = self.scene
        if not (scene.kind == GRIP).any():
            return torch.full(active.shape, -1, device=x0.device)
        distance = torch.cdist(x0, scene.center[:, 0]).masked_fill((scene.kind != GRIP)[:, None], torch.inf)
        nearest, index = distance.min(-1)
        return torch.where(active & (nearest < scene.radius.gather(1, index)), index, -1)

    def surfaces(self, frame: int, grasped: torch.Tensor) -> Surfaces:
        scene = self.scene
        out = Surfaces()
        interval = scene.intervals_s[:, frame, None, None]
        for name in ("center", "half_u", "half_v", "normal"):
            value = getattr(scene, name)
            start = value[:, frame] - (self.origin[:, None] if name == "center" else 0)
            setattr(out, name, wp.from_torch(start.contiguous().float(), dtype=wp.vec3))
            setattr(out, "d_" + name, wp.from_torch(((value[:, frame + 1] - value[:, frame]) / interval).contiguous().float(), dtype=wp.vec3))
        out.radius = wp.from_torch(scene.radius.contiguous().float(), dtype=wp.float32)
        out.friction = wp.from_torch(scene.friction.contiguous().float(), dtype=wp.float32)
        out.kind = wp.from_torch(scene.kind.int().contiguous(), dtype=wp.int32)
        out.grasped = wp.from_torch(grasped.int().contiguous(), dtype=wp.int32)
        out.count = scene.kind.shape[1]
        return out

    def update_grasps(self, frame: int, x: torch.Tensor, thickness: torch.Tensor) -> torch.Tensor:
        """Thickness held by each face pair, NaN when open. ``x`` is in world metres."""
        scene, dx = self.scene, self.config.dx
        pairs = scene.kind.shape[1] // 2
        if not pairs:
            return thickness
        if scene.held is not None:
            holding = scene.held[:, frame] & scene.held[:, frame + 1]
            return torch.where(holding, torch.zeros_like(thickness), torch.full_like(thickness, torch.nan))
        a = slice(0, 2 * pairs, 2)
        b = slice(1, 2 * pairs, 2)
        faces = (scene.kind[:, a] == FACE) & (scene.kind[:, b] == FACE)
        opening = lambda f: ((scene.center[:, f, b] - scene.center[:, f, a]) * scene.normal[:, f, a]).sum(-1)
        gap, opened = opening(frame), opening(frame + 1)
        release = torch.maximum(gap, opened) > thickness + dx
        keep = ~thickness.isnan() & ~release
        d = x[:, None] - scene.center[:, frame, a, None]
        height = (d * scene.normal[:, frame, a, None]).sum(-1)
        inside = self.active_mask[:, None] & (height > -2 * dx) & (height < gap[..., None] + 2 * dx)
        for edge in (scene.half_u, scene.half_v):
            e = edge[:, frame, a]
            length = e.norm(dim=-1).clamp_min(1e-9)
            inside &= ((d * e[:, :, None]).sum(-1) / length[..., None]).abs() <= (length + scene.radius[:, a])[..., None]
        low, high = _masked_quantile(height, inside, 0.02), _masked_quantile(height, inside, 0.98)
        slack = 0.5 * dx  # the grid resolves contact to about half a cell on each side
        close = faces & (inside.sum(-1) >= 10) & (low <= slack) & (high >= gap - slack) & (opened <= high - low + dx)
        fresh = torch.where(close & thickness.isnan(), high - low, torch.full_like(thickness, torch.nan))
        return torch.where(keep, thickness, fresh)

    def balance(self, x, volume, thickness):
        """Set the stress with which the first frame rests on its support and in closed grips."""
        scene, dx = self.scene, self.config.dx
        nodes = torch.stack(torch.meshgrid(*(torch.arange(n, device=x.device) for n in self.shape), indexing="ij"), -1) * dx
        fixed = torch.zeros((self.batch, *self.shape), dtype=torch.bool, device=x.device)
        supported = torch.zeros_like(fixed)
        for b in range(self.batch):
            world = nodes + self.origin[b]
            normal = scene.plane_normal[b]
            if normal.norm() > 0.5:
                supported[b] = ((world - scene.plane_point[b]) * normal).sum(-1) <= 0
            for grip in (scene.kind[b] == GRIP).nonzero()[:, 0].tolist():
                fixed[b] |= (world - scene.center[b, 0, grip]).norm(dim=-1) < scene.radius[b, grip].clamp_min(dx)
            for pair in (~thickness[b].isnan()).nonzero()[:, 0].tolist():
                between = torch.ones(self.shape, dtype=torch.bool, device=x.device)
                heights = [((world - scene.center[b, 0, face]) * scene.normal[b, 0, face]).sum(-1) for face in (2 * pair, 2 * pair + 1)]
                beyond = -(dx - 0.5 * (heights[0] + heights[1])).clamp_min(0)  # as in held_between
                for face, height in zip((2 * pair, 2 * pair + 1), heights):
                    d = world - scene.center[b, 0, face]
                    between &= height >= beyond
                    for edge in (scene.half_u[b, 0, face], scene.half_v[b, 0, face]):
                        length = edge.norm()
                        between &= ((d * edge).sum(-1) / length).abs() <= length + scene.radius[b, face]
                fixed[b] |= between
        stress, self.balance_report = balancing_stress(
            x, self.active_mask, volume, scene.gravity, 1.0, dx, self.shape,
            fixed=fixed, supported=supported, normal=scene.plane_normal)
        self.initial = wp.from_torch((stress * self.density_values[:, None, None, None]).contiguous(), dtype=wp.mat33)

    def _grids(self, grad):
        make = lambda dtype: wp.zeros((self.batch, *self.shape), dtype=dtype, device=self.device, requires_grad=grad)
        return make(wp.vec3), make(wp.float32), make(wp.vec4), make(wp.vec3)

    def step(self, before, after, grids, material, step, surfaces, substep):
        c, momentum, mass, held, velocity = self.config, *grids
        wp.launch(particles_to_grid, dim=(self.batch, self.count), device=self.device, inputs=[
            before.x, before.v, before.C, before.F, self.active, self.volume, self.initial, *material, step, self.density, c.dx, self.holder, surfaces], outputs=[momentum, mass, held])
        wp.launch(update_grid, dim=(self.batch, *self.shape), device=self.device, inputs=[
            momentum, mass, held, self.gravity, self.plane_point, self.plane_normal, surfaces, step, substep, c.dx, self.density,
            self.plane_friction], outputs=[velocity])
        wp.launch(grid_to_particles, dim=(self.batch, self.count), device=self.device, inputs=[
            before.x, before.F, self.active, self.holder, surfaces, velocity, step, material[0], self.yield_stress, self.viscosity, c.dx, self.upper], outputs=[after.x, after.v, after.C, after.F])

    def advance(self, values, material, step, surfaces, start, stop, keep_every=None):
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
            self.step(now, following, grids, material, step, surfaces, substep)
            now, following = following, now
        return kept if keep_every else now.read()

    def differentiate(self, values, adjoint, mu, lam, step, surfaces, start, stop):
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
                array.grad.zero_()
        states[0].load(values)
        tape = wp.Tape()
        with tape:
            for index in range(length):
                self.step(states[index], states[index + 1], grids[index], (mu, lam), step, surfaces, start + index)
        seeds = {getattr(states[length], name): wp.from_torch(value.contiguous(), dtype=dtype)
                 for (name, dtype), value in zip(_State.SHAPES, adjoint)}
        tape.backward(grads=seeds)
        return states[0].adjoint(), wp.to_torch(mu.grad).clone(), wp.to_torch(lam.grad).clone()


class _SceneRollout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0, mu, lam, active, volume, yield_stress, viscosity, density, scene, config):
        run = _Rollout(scene, x0, active, volume, yield_stress, viscosity, density, config)
        batch, count = x0.shape[:2]
        identity = torch.eye(3, device=x0.device).expand(batch, count, 3, 3)
        state = ((x0 - run.origin[:, None]).contiguous(), torch.zeros_like(x0), torch.zeros_like(identity).contiguous(), identity.contiguous())
        material = tuple(wp.from_torch(v.contiguous(), dtype=wp.float32) for v in (mu, lam))
        limit = config.cfl * config.dx / float(wave_speed(mu, lam, density).max())
        thickness = torch.full((batch, scene.kind.shape[1] // 2), torch.nan, device=x0.device)
        if config.start_in_equilibrium:
            run.balance(state[0], volume, run.update_grasps(0, x0, thickness))
        states, grasps, substeps = [state], [], []
        for frame in range(scene.intervals_s.shape[1]):
            thickness = run.update_grasps(frame, state[0] + run.origin[:, None], thickness)
            grasped = ~thickness.isnan()
            steps = config.substeps_per_frame or int(math.ceil(float(scene.intervals_s[:, frame].max()) / limit))
            step = wp.from_torch((scene.intervals_s[:, frame] / steps).contiguous().float(), dtype=wp.float32)
            state = run.advance(state, material, step, run.surfaces(frame, grasped), 0, steps)
            states.append(state)
            grasps.append(grasped)
            substeps.append(steps)
        run.scratch = None
        ctx.run, ctx.states, ctx.grasps, ctx.substeps = run, states, grasps, substeps
        ctx.save_for_backward(mu, lam)
        ctx.set_materialize_grads(False)
        positions = torch.stack([s[0] for s in states], 1) + run.origin[:, None, None]
        grasps = torch.stack(grasps, 1)
        ctx.mark_non_differentiable(grasps)
        return positions, torch.stack([s[3] for s in states], 1), grasps, torch.tensor(substeps)

    @staticmethod
    def backward(ctx, grad_x, grad_F, _grasps, _substeps):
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
            surfaces = run.surfaces(frame, ctx.grasps[frame])
            for start, values in reversed(run.advance(ctx.states[frame], material, step, surfaces, 0, steps, keep_every=length)):
                adjoint, d_mu, d_lam = run.differentiate(values, adjoint, mu, lam, step, surfaces, start, min(start + length, steps))
                grad_mu += d_mu
                grad_lam += d_lam
        adjoint = add_output(adjoint, 0)
        run.scratch = run.taped = None
        ctx.states = None
        if not all(torch.isfinite(v).all() for v in (grad_mu, grad_lam, adjoint[0])):
            raise FloatingPointError("Simulator gradient is not finite")
        return adjoint[0], grad_mu, grad_lam, None, None, None, None, None, None, None


def simulate(x0, E_pa, nu, scene: Scene, config: SceneMPMConfig = SceneMPMConfig(), active=None, volume=None, yield_stress_pa=None, viscosity_pa_s=None, density=None):
    """Roll B scenes of N particles forward.

    Returns positions (B, T, N, 3) and deformation gradients (B, T, N, 3, 3), both
    differentiable in ``x0``, ``E_pa`` and ``nu``, plus the grasp state per frame.
    ``volume`` (B, N) is the relative volume of each particle, equal by default.
    ``yield_stress_pa`` (B,) is where the material stops springing back, as in dough; infinite, the default, is elastic.
    ``viscosity_pa_s`` (B,) resists the flow beyond it, 0 by default.
    ``density`` (B,) in kg/m3 is ``config.density`` by default.
    The returned deformation is the elastic part only.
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
    positions, deformation, grasps, substeps = _SceneRollout.apply(x0.float(), mu, lam, active, volume, yield_stress, viscosity, density, scene, config)
    return {"positions": positions, "deformation": deformation, "grasped": grasps, "substeps": substeps}
