"""One contact law for any moving surface, in metres, seconds and pascals.

Datasets describe whatever touches the object as small surface patches. The
simulator only sees patches, so it has no notion of grippers, hands or datasets.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import warp as wp

from .empm_mpm.mpm_data_structure import MPMModelStruct, MPMStateStruct

ORIENTED, SPHERE, CUBE = 0, 1, 2


@dataclass
class SurfacePatches:
    """Patch trajectories. ``body`` groups patches that form one rigid or soft surface."""

    positions: torch.Tensor  # (T, P, 3) metres
    normals: torch.Tensor  # (T, P, 3) outward; ignored unless shape is ORIENTED
    radius: torch.Tensor  # (P,) metres
    body: torch.Tensor  # (P,) contiguous ids starting at zero
    shape: int = ORIENTED
    # Bonded patches carry the object with them. They are for tracked points whose
    # opposing surface was never observed, where friction has nothing to press on.
    bonded: bool = False
    # Bodies come in facing pairs (0,1), (2,3), ... While a pair squeezes material,
    # everything between its two faces moves with them, so it cannot turn in the grip.
    clamped: bool = False
    # (T, pairs) grasp labels, for training on recordings that have tactile sensing.
    # Leave empty for vision-only simulation, which decides grasps from geometry.
    held: torch.Tensor | None = None

    def __post_init__(self):
        frames, count, _ = self.positions.shape
        if self.normals.shape != (frames, count, 3):
            raise ValueError("Patch normals must match patch positions")
        if self.radius.shape != (count,) or self.body.shape != (count,):
            raise ValueError("Patch radius and body must have one value per patch")
        if count and (self.body.diff() < 0).any():
            raise ValueError("Patches must be sorted by body")
        if self.clamped and (self.shape != ORIENTED or (count and int(self.body.max()) % 2 == 0)):
            raise ValueError("Clamping needs oriented patches in facing pairs")
        if self.held is not None and (not self.clamped or self.held.shape != (frames, (int(self.body.max()) + 1) // 2)):
            raise ValueError("Held needs clamped patches and one flag per frame and pair")


def pad_patches(corners: torch.Tensor, rows: int = 12, cols: int = 32) -> SurfacePatches:
    """Tile (T, J, 3, 3) pad corners; jaws come in opposing pairs."""
    frames, jaws = corners.shape[:2]
    origin, edge_u, edge_v = corners[:, :, 0], corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0]
    u = (torch.arange(cols, dtype=corners.dtype, device=corners.device) + 0.5) / cols
    v = (torch.arange(rows, dtype=corners.dtype, device=corners.device) + 0.5) / rows
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    uu, vv = uu.reshape(-1, 1), vv.reshape(-1, 1)
    points = origin[:, :, None] + uu * edge_u[:, :, None] + vv * edge_v[:, :, None]
    normal = torch.nn.functional.normalize(torch.linalg.cross(edge_u, edge_v, dim=-1), dim=-1)
    other = torch.arange(jaws, device=corners.device) ^ 1
    inward = ((origin[:, other] - origin) * normal).sum(-1, keepdim=True)
    normal = torch.where(inward >= 0, normal, -normal)
    tile = torch.stack((edge_u[0].norm(dim=-1) / cols, edge_v[0].norm(dim=-1) / rows), -1).norm(dim=-1) / 2
    count = rows * cols
    return SurfacePatches(
        positions=points.reshape(frames, -1, 3),
        normals=normal[:, :, None].expand(-1, -1, count, -1).reshape(frames, -1, 3),
        radius=tile.repeat_interleave(count) * 1.001,
        body=torch.arange(jaws, device=corners.device).repeat_interleave(count),
    )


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


@wp.kernel
def collide_patches(
    state: MPMStateStruct, model: MPMModelStruct,
    points: wp.array(dtype=wp.vec3), velocities: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float), start: int, end: int, low: wp.vec3i,
    shape: int, bonded: int, depth: float, friction: float,
):
    i, j, k = wp.tid()
    x, y, z = i + low[0], j + low[1], k + low[2]
    if state.grid_m[x, y, z] <= 1e-15:
        return
    node = wp.vec3(float(x), float(y), float(z)) * model.dx
    best = float(1.0e9)
    nearest = int(-1)
    n = wp.vec3(0.0)
    for s in range(start, end):
        d = node - points[s]
        score = float(1.0e9)
        direction = normals[s]
        if shape == 0:
            height = wp.dot(d, direction)
            lateral = wp.length(d - height * direction)
            if height <= 0.0 and height >= -depth and lateral <= radius[s]:
                score = lateral
        elif shape == 1:
            distance = wp.length(d)
            if distance <= radius[s]:
                score = distance
                direction = wp.normalize(d)
        else:
            if wp.max(wp.max(wp.abs(d[0]), wp.abs(d[1])), wp.abs(d[2])) < radius[s]:
                score = wp.length(d)
        if score < best:
            best = score
            nearest = s
            n = direction
    if nearest < 0:
        return
    if bonded == 1:
        state.grid_v_out[x, y, z] = velocities[nearest]
    else:
        state.grid_v_out[x, y, z] = contact_velocity(state.grid_v_out[x, y, z], velocities[nearest], n, friction)


@wp.kernel
def clamp_between(
    state: MPMStateStruct, model: MPMModelStruct,
    points: wp.array(dtype=wp.vec3), velocities: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float), start: int, middle: int, end: int, low: wp.vec3i,
):
    """Interpolate the velocities of two facing surfaces across the gap between them."""
    i, j, k = wp.tid()
    x, y, z = i + low[0], j + low[1], k + low[2]
    if state.grid_m[x, y, z] <= 1e-15:
        return
    node = wp.vec3(float(x), float(y), float(z)) * model.dx
    best = wp.vec2(1.0e9, 1.0e9)
    height = wp.vec2(-1.0, -1.0)
    v0 = wp.vec3(0.0)
    v1 = wp.vec3(0.0)
    for s in range(start, end):
        d = node - points[s]
        h = wp.dot(d, normals[s])
        lateral = wp.length(d - h * normals[s])
        if h < 0.0 or lateral > radius[s]:
            continue
        if s < middle:
            if lateral < best[0]:
                best = wp.vec2(lateral, best[1])
                height = wp.vec2(h, height[1])
                v0 = velocities[s]
        elif lateral < best[1]:
            best = wp.vec2(best[0], lateral)
            height = wp.vec2(height[0], h)
            v1 = velocities[s]
    if height[0] < 0.0 or height[1] < 0.0:
        return
    t = height[0] / wp.max(height[0] + height[1], 1.0e-9)
    state.grid_v_out[x, y, z] = v0 * (1.0 - t) + v1 * t


@wp.kernel
def collide_plane(
    state: MPMStateStruct, model: MPMModelStruct, point: wp.vec3, normal: wp.vec3, friction: float,
):
    x, y, z = wp.tid()
    if state.grid_m[x, y, z] <= 1e-15:
        return
    if wp.dot(wp.vec3(float(x), float(y), float(z)) * model.dx - point, normal) <= 0.0:
        state.grid_v_out[x, y, z] = contact_velocity(state.grid_v_out[x, y, z], wp.vec3(0.0), normal, friction)


class SurfaceContact:
    """Grid boundary hook, called between the grid update and grid-to-particle."""

    def __init__(self, patches: SurfacePatches | None, origin: torch.Tensor, grid: int, dx: float,
                 friction: float, plane: tuple[torch.Tensor, torch.Tensor] | None = None):
        self.patches, self.origin, self.grid, self.dx = patches, origin, grid, dx
        self.friction, self.plane, self.plane_friction = friction, plane, friction
        self.bodies = []
        if patches is not None and patches.positions.shape[1]:
            _, counts = torch.unique_consecutive(patches.body, return_counts=True)
            ends = counts.cumsum(0).tolist()
            self.bodies = list(zip([0, *ends[:-1]], ends))
            self.radius = wp.from_torch(patches.radius.contiguous().float())
            self.enabled = [True] * len(self.bodies)
        self.grasped = {}  # left body -> object thickness when the pair closed on it

    def update_grasps(self, frame: int, points: torch.Tensor) -> None:
        """Grasp when both faces touch the material; release once they open past its thickness."""
        if not self.bodies or not self.patches.clamped:
            return
        if self.patches.held is not None:
            # Hold through an interval only if the pair holds at both of its ends.
            after = min(frame + 1, len(self.patches.held) - 1)
            now = (self.patches.held[frame] & self.patches.held[after]).tolist()
            self.grasped = {2 * pair: None for pair, held in enumerate(now) if held}
            return
        for left in range(0, len(self.bodies), 2):
            (a0, a1), (b0, b1) = self.bodies[left], self.bodies[left + 1]
            face, normal = self.patches.positions[frame, a0:a1], self.patches.normals[frame, a0]
            origin = face.mean(0)
            gap = ((self.patches.positions[frame, b0:b1].mean(0) - origin) @ normal).item()
            # Look at the end of the interval too: a pair that opens during it must let go before it pulls.
            after = min(frame + 1, len(self.patches.positions) - 1)
            opened = ((self.patches.positions[after, b0:b1].mean(0) - self.patches.positions[after, a0:a1].mean(0))
                      @ self.patches.normals[after, a0]).item()
            if left in self.grasped:
                if max(gap, opened) > self.grasped[left] + self.dx:
                    del self.grasped[left]
                continue
            height = (points - origin) @ normal
            inside = torch.cdist(points - height[:, None] * normal, face).amin(1) <= self.patches.radius[a0]
            inside &= (height > -2 * self.dx) & (height < gap + 2 * self.dx)
            if int(inside.sum()) < 10:
                continue
            low, high = torch.quantile(height[inside], torch.tensor([0.02, 0.98], device=points.device)).tolist()
            # The grid resolves contact to about half a cell on each side.
            slack = 0.5 * self.dx
            if low <= slack and high >= gap - slack and opened <= high - low + self.dx:
                self.grasped[left] = high - low

    def set_interval(self, frame: int, duration: float) -> None:
        if self.bodies:
            self.x0 = self.patches.positions[frame] - self.origin
            self.velocity = (self.patches.positions[frame + 1] - self.patches.positions[frame]) / duration
            self.n0, self.n1 = self.patches.normals[frame], self.patches.normals[frame + 1]
            self.duration = duration
            self.v_wp = wp.from_torch(self.velocity.contiguous().float(), dtype=wp.vec3)

    def hold(self) -> None:
        """Keep every patch at its first pose."""
        if self.bodies:
            self.x0, self.velocity = self.patches.positions[0] - self.origin, torch.zeros_like(self.patches.positions[0])
            self.n0 = self.n1 = self.patches.normals[0]
            self.duration = 1.0
            self.v_wp = wp.from_torch(self.velocity.contiguous().float(), dtype=wp.vec3)

    def apply(self, model, state, elapsed: float, device: str) -> None:
        if self.bodies:
            points = self.x0 + self.velocity * elapsed
            normals = torch.nn.functional.normalize(torch.lerp(self.n0, self.n1, elapsed / self.duration), dim=-1)
            points_wp = wp.from_torch(points.contiguous().float(), dtype=wp.vec3)
            normals_wp = wp.from_torch(normals.contiguous().float(), dtype=wp.vec3)
            depth = 2.0 * self.dx
            for index, (start, end) in enumerate(self.bodies):
                if not self.enabled[index]:
                    continue
                reach = depth if self.patches.shape == ORIENTED else 0.0
                margin = reach + self.patches.radius[start:end].max()
                low = ((points[start:end].amin(0) - margin) / self.dx).floor().long().clamp(0, self.grid)
                high = ((points[start:end].amax(0) + margin) / self.dx).ceil().long().clamp(-1, self.grid - 1) + 1
                size = (high - low).tolist()
                if min(size) <= 0:
                    continue
                wp.launch(collide_patches, dim=size, device=device, inputs=[
                    state, model, points_wp, self.v_wp, normals_wp, self.radius, start, end,
                    wp.vec3i(*low.tolist()), self.patches.shape, int(self.patches.bonded), depth, self.friction])
            for left in self.grasped:
                start, middle, end = self.bodies[left][0], *self.bodies[left + 1]
                margin = self.patches.radius[start:end].max()
                low = ((points[start:end].amin(0) - margin) / self.dx).floor().long().clamp(0, self.grid)
                high = ((points[start:end].amax(0) + margin) / self.dx).ceil().long().clamp(-1, self.grid - 1) + 1
                size = (high - low).tolist()
                if min(size) > 0:
                    wp.launch(clamp_between, dim=size, device=device, inputs=[
                        state, model, points_wp, self.v_wp, normals_wp, self.radius, start, middle, end,
                        wp.vec3i(*low.tolist())])
        if self.plane is not None:
            point, normal = self.plane
            wp.launch(collide_plane, dim=(self.grid,) * 3, device=device, inputs=[
                state, model, wp.vec3(*(point.to(self.origin) - self.origin).tolist()), wp.vec3(*normal.tolist()), self.plane_friction])


def wave_speed(E: float, nu: float, density: float) -> float:
    return (E * (1 - nu) / ((1 + nu) * (1 - 2 * nu)) / density) ** 0.5


@torch.no_grad()
def rollout(points, intervals_s, patches, *, E_pa, nu, density, gravity, friction, dx, plane=None, plane_friction=None,
            cfl=0.3, margin_m=0.15, on_frame=None, balance_iterations=0, settle_s=0.3, settle_damping=60.0,
            device="cuda:0"):
    """Forward MPM in SI units. Returns (T, N, 3) positions in the input frame.

    The observed first frame already carries its own weight. With
    ``balance_iterations`` the unloaded shape is solved for, so that the object
    settles into the observed shape under gravity before the recording starts.
    """
    from .empm_mpm.mpm_data_structure import MPMModelStruct as Model, MPMStateStruct as State
    from .empm_mpm.mpm_solver_diff import MPMWARPDiff

    points = points.float().to(device)
    reference = points if patches is None else torch.cat((points, patches.positions.reshape(-1, 3)))
    origin = reference.amin(0) - margin_m
    length = float((reference.amax(0) + margin_m - origin).max())
    grid = int(length / dx) + 1
    if grid > 320:
        raise ValueError(f"Grid of {grid}^3 is too large; raise dx or trim the scene")
    limit = grid * dx
    initial = (points - origin).contiguous()
    count = len(points)
    state = State()
    state.init(count, device=device, requires_grad=False)
    volume = torch.full((count,), 1e-6, device=device)
    state.from_torch(initial, volume, None, torch.zeros_like(initial), n_grid=grid, grid_lim=limit,
                     device=device, requires_grad=False)
    state.reset_density(tensor_density=torch.full((count,), float(density), device=device),
                        selection_mask=None, device=device, update_mass=True)
    model = Model()
    model.init(count, device=device, requires_grad=False)
    model.init_other_params(n_grid=grid, grid_lim=limit, device=device)
    model.gravitational_accelaration = wp.vec3(*gravity)
    solver = MPMWARPDiff()
    solver.initialize(count, n_grid=grid, grid_lim=limit, device=device)
    solver.set_parameters_dict(model, state, {"material": "jelly", "grid_v_damping_scale": 1.0}, device=device)
    solver.set_E_nu(model, float(E_pa), float(nu), device=device)
    solver.prepare_mu_lam(model, state, device=device)

    contact = SurfaceContact(patches, origin, grid, dx, friction, plane)
    contact.plane_friction = friction if plane_friction is None else plane_friction
    clock = {"elapsed": 0.0}
    solver.grid_postprocess.append(_no_op)
    solver.collider_params.append(0)
    solver.modify_bc.append(lambda time, dt, param: contact.apply(model, clock["state"], clock["elapsed"], device))
    step_limit = cfl * dx / wave_speed(E_pa, nu, density)
    step_dt = lambda duration: duration / int(-(-duration // step_limit))
    total = 0

    def advance(state, duration, moving):
        nonlocal total
        steps = int(-(-duration // step_limit))
        for step in range(steps):
            clock["elapsed"] = duration * step / steps if moving else 0.0
            clock["state"] = state
            following = state.partial_clone(requires_grad=False)
            solver.p2g2p_differentiable(model, state, following, duration / steps, device=device)
            state = following
        total += steps
        return state

    def settle(shape):
        state.reset_state(shape.contiguous(), None, torch.zeros_like(shape), device=device, requires_grad=False)
        contact.hold()
        model.grid_v_damping_scale = float(torch.exp(torch.tensor(-settle_damping * step_dt(settle_s))))
        settled = advance(state, settle_s, moving=False)
        model.grid_v_damping_scale = 1.0
        return settled

    residual = None
    contact.update_grasps(0, points)
    if balance_iterations and (contact.bodies or plane is not None):
        rest = initial.clone()
        for _ in range(balance_iterations):
            rest = rest + initial - wp.to_torch(settle(rest).particle_x)
        state = settle(rest)
        residual = (wp.to_torch(state.particle_x) - initial).norm(dim=-1).mean().item() * 1000
    frames = [wp.to_torch(state.particle_x).clone() + origin]
    for frame, duration in enumerate(intervals_s):
        contact.set_interval(frame, float(duration))
        if frame:
            contact.update_grasps(frame, frames[-1])
        if on_frame is not None:
            on_frame(frame, frames[-1], contact)
        state = advance(state, float(duration), moving=True)
        frames.append(wp.to_torch(state.particle_x).clone() + origin)
    return torch.stack(frames), {"grid": grid, "substeps": total, "balance_residual_mm": residual}


@wp.kernel
def _no_op(time: float, dt: float, state: MPMStateStruct, model: MPMModelStruct, param: int):
    pass
