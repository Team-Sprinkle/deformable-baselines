"""The MPM of ``scene_mpm`` on the grid of the first frame: total Lagrangian.

Particles keep the nodes that they have in the first frame, however far they move. What belongs together therefore
stays connected when it is stretched, and what lay apart in the first frame never merges. In return an object does
not collide with itself unless ``self_contact`` is on, and cannot tear.

``self_contact`` is the contact between material points of BladeMaster (arXiv 2609.27342, equations 10, 11 and 13).
Particles that are close now, but were no neighbours in the first frame, push each other like balls, and each passes
its push on to its own nodes. Friction here has no memory of where a contact began: it slows sliding, but does not hold
for ever. The paper gives neither the size of the balls nor which particles are neighbours; see ``ball``, NEIGHBOURS.

``body_contact`` "push" is its contact with tools (equations 14 to 16). Nodes that follow a gripper pass each other when
its fingers close, for they belong to the material, and turn it inside out. Here a body only pushes out the particles
that enter it, and holds them by friction, with a spring that remembers where each began to stick. Not as there: what
starts out deep inside a body leaves it no faster than PUSH_OUT, and of the parts that a particle touches only the one
it is deepest in and the deepest from the other side count. The friction coefficient is not given there either.
"""

from __future__ import annotations

import math

import torch
import warp as wp

from .scene_mpm import (
    ELASTIC, MEET_SUBSTEPS, TEAM, WINDOW_STEP, Bodies, _Rollout, _State, base_node, bearable, body_velocity,
    closest_rotation, constant, contact_velocity, distance_to, fits, gather_velocity, nearest_part, normal_of, pulled,
    spline, touches_any, yielded,
)

NEIGHBOURS = 2.0  # cells; what was closer in the first frame shares nodes and is held apart by its stiffness
FARTHEST_M = 0.012  # looking farther for particles that may meet soon would cost too much
SEARCH, FOLLOW = 40, 4  # rounds in which the fastest vibration is found at first, and followed in each frame
CALM = 0.75  # share of the longest steady step that is used
SPARE_M = 0.002  # least room in the lists of particles that may meet
CELLS = 64  # in each direction of the table in which particles look for others; farther ones start over at 0
PUSH_OUT = 0.5  # m/s
STICK, DAMP = 0.5, 0.5  # stiffness and damping of the friction spring, over the most that one substep can take
LISTED = 32  # others that each particle has room for at first
ROUNDING = 1.0e-4  # cells by which the mean place of a node may be off


@wp.func
def nominal_stress(f: wp.mat33, turn: wp.mat33, natural: wp.mat33, initial: wp.mat33, mu: float, lam: float):
    """``internal_stress`` as force per area of the first frame.

    ``turn`` is the rotation of ``f``. ``natural`` leads from the shape of the first frame to the one without stress. It only changes when the material flows.
    """
    a, b, c = f[0], f[1], f[2]
    cofactor = wp.matrix_from_rows(wp.cross(b, c), wp.cross(c, a), wp.cross(a, b))
    stress = 2.0 * mu * (f - turn) + cofactor * (lam * (wp.determinant(f) - 1.0)) + f * bearable(initial, mu)
    return stress * wp.transpose(natural)


@wp.func
def ball(volume: float, particle_volume: float):
    """Radius of a particle as wide as the cube of its volume."""
    return 0.5 * wp.pow(volume * particle_volume, 1.0 / 3.0)


@wp.kernel
def mark_touched_places(
    x: wp.array2d(dtype=wp.vec3), reference: wp.array2d(dtype=wp.vec3), active: wp.array2d(dtype=int), s: Bodies, step: wp.array(dtype=float), substep: int, clock: wp.array(dtype=int),
    dx: float, volume: wp.array2d(dtype=float), density: wp.array2d(dtype=float), yield_stress: wp.array2d(dtype=float), corner: wp.array(dtype=wp.vec3i), particle_volume: float,
    touched: wp.array4d(dtype=wp.vec2),
):
    """``mark_touched`` where the particle is now, for the nodes of the first frame.

    A particle touches with the surface of its ball, as when it meets others. By its centre alone, a finger would hold
    on to a few of them, and one more or less would decide which of two hands the object follows.
    """
    b, p = wp.tid()
    if active[b, p] == 0 or volume[b, p] == 0.0:
        return
    if not touches_any(s, b, x[b, p], float(clock[0] + substep) * step[b], ball(volume[b, p], particle_volume)):
        return
    place = base_node(reference[b, p], 1.0 / dx)
    base = place - corner[b]
    if not fits(base, touched.shape[1], touched.shape[2], touched.shape[3]):
        return
    w = spline(reference[b, p] / dx - wp.vec3(float(place[0]), float(place[1]), float(place[2])))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                weight = volume[b, p] * density[b, p] * w[i, 0] * w[j, 1] * w[k, 2]
                wp.atomic_add(touched, b, base[0] + i, base[1] + j, base[2] + k, wp.vec2(weight, weight * yield_stress[b, p]))


@wp.func
def pushed_apart(apart: wp.vec3, relative: wp.vec3, radii: float, part: float, friction: float, step: float):
    """What a contact adds to the velocity of one of two balls. ``part`` is the other's share of their mass."""
    distance = wp.length(apart)
    if distance < 1.0e-9:
        return wp.vec3(0.0)
    n = apart / distance
    along = wp.dot(relative, n)
    overlap = radii - (distance + wp.min(step * along, 0.0))
    if overlap <= 0.0:
        return wp.vec3(0.0)
    push = overlap / step
    sliding = relative - along * n
    speed = wp.sqrt(wp.dot(sliding, sliding) + 1.0e-12)
    return part * (push * n - sliding * (wp.min(friction * push, speed) / speed))


@wp.func
def cell_of(at: wp.vec3):
    """Number of the cell of the table that the place ``at``, in cells, belongs to."""
    x = wp.mod(wp.floor(at[0]), float(CELLS))
    y = wp.mod(wp.floor(at[1]), float(CELLS))
    z = wp.mod(wp.floor(at[2]), float(CELLS))
    return (int(x) * CELLS + int(y)) * CELLS + int(z)


@wp.kernel(enable_backward=False)
def find_meeting(
    starts: wp.array(dtype=int), sorted_ids: wp.array(dtype=int), width: float, points: wp.array(dtype=wp.vec3), sorted_points: wp.array(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), drift: wp.array(dtype=wp.vec3), reference: wp.array2d(dtype=wp.vec3), volume: wp.array2d(dtype=float),
    active: wp.array2d(dtype=int), widest: float, fastest: float, ahead: float, spare: float, neighbours: float,
    others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int), most: wp.array(dtype=int),
):
    """List for each particle those that were no neighbours and could touch it within the time ``ahead``, or, with
    ``spare`` room, before the two have come closer by that."""
    b, p = wp.tid()
    count = reference.shape[1]
    count_of[b, p] = 0
    if active[b, p] == 0 or volume[b, p] == 0.0:
        return
    at = points[b * count + p]
    reach = wp.min(widest + (wp.length(v[b, p] - drift[b]) + fastest) * ahead, FARTHEST_M)
    if spare > 0.0:
        reach = widest + spare
    found = int(0)
    for near_cell in range(27):
        cell = cell_of(at / width + wp.vec3(float(near_cell // 9 - 1), float(near_cell // 3 % 3 - 1), float(near_cell % 3 - 1)))
        for place in range(starts[cell], starts[cell + 1]):
            apart = wp.length_sq(sorted_points[place] - at)
            if apart < reach * reach:
                other = sorted_ids[place]
                if other // count != b:
                    continue
                q = other % count
                if wp.length_sq(reference[b, q] - reference[b, p]) > neighbours * neighbours:
                    near = widest + wp.length(v[b, q] - v[b, p]) * ahead
                    if spare > 0.0:
                        near = reach
                    if apart < near * near:
                        if found < others.shape[2]:
                            others[b, p, found] = q
                        found += 1
    count_of[b, p] = wp.min(found, others.shape[2])
    if found > 0:
        wp.atomic_max(most, 0, found)


@wp.kernel(enable_backward=False)
def count_meeting(
    others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int),
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), volume: wp.array2d(dtype=float),
    step: wp.array(dtype=float), particle_volume: float,
    met: wp.array2d(dtype=int),
):
    """How many others each particle overlaps now or will in this substep."""
    b, p = wp.tid()
    many = int(0)
    for n in range(count_of[b, p]):
        q = others[b, p, n]
        apart = x[b, p] - x[b, q]
        distance = wp.length(apart)
        along = wp.dot(v[b, p] - v[b, q], apart) / wp.max(distance, 1.0e-9)
        if distance + wp.min(step[b] * along, 0.0) < ball(volume[b, p], particle_volume) + ball(volume[b, q], particle_volume):
            many += 1
    met[b, p] = many


@wp.kernel
def push_apart(
    others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int), met: wp.array2d(dtype=int),
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), volume: wp.array2d(dtype=float), density: wp.array2d(dtype=float),
    friction: wp.array(dtype=float), step: wp.array(dtype=float), particle_volume: float,
    v_out: wp.array2d(dtype=wp.vec3),
):
    """Velocities after the parts of the object that meet have pushed each other."""
    b, p = wp.tid()
    change = wp.vec3(0.0)
    for n in range(count_of[b, p]):
        q = others[b, p, n]
        other = volume[b, q] * (density[b, q] / density[b, p])
        # Each push alone would undo its overlap. Together they must not undo it many times over.
        change += pushed_apart(
            x[b, p] - x[b, q], v[b, p] - v[b, q], ball(volume[b, p], particle_volume) + ball(volume[b, q], particle_volume),
            other / (volume[b, p] + other), friction[b], step[b]) / float(wp.max(wp.max(met[b, p], met[b, q]), 1))
    v_out[b, p] = v[b, p] + change


@wp.func
def gap(s: Bodies, b: int, q: int, at: wp.vec3, t: float):
    return distance_to(s, b, q, at, t, 1.0e9)


@wp.func_grad(gap)
def adj_gap(s: Bodies, b: int, q: int, at: wp.vec3, t: float, adj_ret: float):
    wp.adjoint[at] += normal_of(s, b, q, at, t) * adj_ret


@wp.func
def deepest(s: Bodies, b: int, at: wp.vec3, t: float, radius: float, against: wp.vec3):
    """The part that a ball is deepest in, of those that push ``against`` a direction; -1 if it touches none."""
    found = int(-1)
    nearest = float(radius)
    for q in range(s.count):
        if wp.length(at - s.position[b, q] - t * s.linear[b, q]) < s.reach[b, q] + radius:
            distance = distance_to(s, b, q, at, t, nearest)
            if distance < nearest and wp.dot(normal_of(s, b, q, at, t), against) <= 0.0:
                nearest = distance
                found = q
    return found


@wp.func_grad(deepest)
def adj_deepest(s: Bodies, b: int, at: wp.vec3, t: float, radius: float, against: wp.vec3, adj_ret: int):
    pass  # which part it is does not vary smoothly


@wp.func
def remembered(name: int, one: wp.vec4, other: wp.vec4, n: wp.vec3):
    """How far a particle has been drawn from where it began to stick to this part, along its surface."""
    drawn = wp.vec3(0.0)
    if int(one[3]) == name + 1:
        drawn = wp.vec3(one[0], one[1], one[2])
    elif int(other[3]) == name + 1:
        drawn = wp.vec3(other[0], other[1], other[2])
    return drawn - n * wp.dot(drawn, n)


@wp.func
def pressed(relative: wp.vec3, n: wp.vec3, overlap: float, step: float):
    """Speed that a body gives to a particle along its normal: it stops the approach and removes the overlap."""
    return wp.max(wp.min(overlap / step, PUSH_OUT) - wp.min(wp.dot(relative, n), 0.0), 0.0)


@wp.func
def dragged(relative: wp.vec3, n: wp.vec3, drawn: wp.vec3, limit: float, step: float):
    """Velocity that friction adds, no more than ``limit``."""
    sliding = relative - n * wp.dot(relative, n)
    wanted = -(STICK * STICK / step) * drawn - (2.0 * DAMP * STICK) * sliding
    size = wp.sqrt(wp.dot(wanted, wanted) + 1.0e-16)
    if size <= limit:
        return wanted
    return wanted * (limit / size)


@wp.func
def drawn_after(relative: wp.vec3, n: wp.vec3, drawn: wp.vec3, drag: wp.vec3, limit: float, step: float):
    """The spring after this substep. Where the particle slides, it is as long as the friction holds it."""
    sliding = relative - n * wp.dot(relative, n)
    if wp.length(-(STICK * STICK / step) * drawn - (2.0 * DAMP * STICK) * sliding) <= limit:
        return drawn + step * sliding
    return -(drag + (2.0 * DAMP * STICK) * sliding) * (step / (STICK * STICK))


@wp.kernel
def push_off_bodies(
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), flying: wp.array2d(dtype=wp.vec3), one: wp.array2d(dtype=wp.vec4), other: wp.array2d(dtype=wp.vec4),
    active: wp.array2d(dtype=int), volume: wp.array2d(dtype=float), particle_volume: float, s: Bodies, step: wp.array(dtype=float), substep: int, clock: wp.array(dtype=int), friction: float,
    v_out: wp.array2d(dtype=wp.vec3), one_out: wp.array2d(dtype=wp.vec4), other_out: wp.array2d(dtype=wp.vec4),
):
    """Velocities after the bodies have pushed out what enters them, from one side or, between two fingers, from both."""
    b, p = wp.tid()
    change = wp.vec3(0.0)
    first_drawn = wp.vec4(0.0, 0.0, 0.0, 0.0)
    second_drawn = wp.vec4(0.0, 0.0, 0.0, 0.0)
    if active[b, p] != 0 and volume[b, p] > 0.0:
        now = float(clock[0] + substep) * step[b]
        radius = ball(volume[b, p], particle_volume)
        q = deepest(s, b, x[b, p], now, radius, wp.vec3(0.0))
        if q >= 0:
            n = normal_of(s, b, q, x[b, p], now)
            relative = v[b, p] - body_velocity(s, b, q, x[b, p], now)
            press = pressed(relative, n, radius - gap(s, b, q, x[b, p], now), step[b])
            drawn = remembered(s.name[q], one[b, p], other[b, p], n)
            drag = dragged(relative, n, drawn, friction * press, step[b])
            after = drawn_after(relative, n, drawn, drag, friction * press, step[b])
            first_drawn = wp.vec4(after[0], after[1], after[2], float(s.name[q] + 1))
            change = change + n * press + drag
            r = deepest(s, b, x[b, p], now, radius, n)
            if r >= 0 and r != q:
                m = normal_of(s, b, r, x[b, p], now)
                relative_r = v[b, p] - body_velocity(s, b, r, x[b, p], now)
                press_r = pressed(relative_r, m, radius - gap(s, b, r, x[b, p], now), step[b])
                drawn_r = remembered(s.name[r], one[b, p], other[b, p], m)
                drag_r = dragged(relative_r, m, drawn_r, friction * press_r, step[b])
                after_r = drawn_after(relative_r, m, drawn_r, drag_r, friction * press_r, step[b])
                second_drawn = wp.vec4(after_r[0], after_r[1], after_r[2], float(s.name[r] + 1))
                change = change + m * press_r + drag_r
    v_out[b, p] = flying[b, p] + change
    one_out[b, p] = first_drawn
    other_out[b, p] = second_drawn


@wp.kernel
def particles_to_places(
    reference: wp.array2d(dtype=wp.vec3), x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), C: wp.array2d(dtype=wp.mat33), F: wp.array2d(dtype=wp.mat33), natural: wp.array2d(dtype=wp.mat33),
    active: wp.array2d(dtype=int), volume: wp.array2d(dtype=float), initial: wp.array2d(dtype=wp.mat33), mu: wp.array2d(dtype=float), lam: wp.array2d(dtype=float),
    step: wp.array(dtype=float), density: wp.array2d(dtype=float), dx: float, corner: wp.array(dtype=wp.vec3i), lost: wp.array(dtype=int),
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float), moment: wp.array4d(dtype=wp.vec3),
):
    b, p = wp.tid()
    if active[b, p] == 0 or volume[b, p] == 0.0:
        return
    inv_dx = 1.0 / dx
    place = base_node(reference[b, p], inv_dx)
    base = place - corner[b]
    if not fits(base, mass.shape[1], mass.shape[2], mass.shape[3]):
        lost[0] = 1
        return
    fx = reference[b, p] * inv_dx - wp.vec3(float(place[0]), float(place[1]), float(place[2]))
    w = spline(fx)
    turn = C[b, p] - nominal_stress(F[b, p], closest_rotation(F[b, p]), natural[b, p], initial[b, p], mu[b, p], lam[b, p]) * (4.0 * inv_dx * inv_dx * step[b] / density[b, p])
    moved = F[b, p] * wp.inverse(natural[b, p])  # deformation since the first frame
    heavy = volume[b, p] * density[b, p]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                offset = (wp.vec3(float(i), float(j), float(k)) - fx) * dx
                weight = heavy * w[i, 0] * w[j, 1] * w[k, 2]
                wp.atomic_add(momentum, b, base[0] + i, base[1] + j, base[2] + k, weight * (v[b, p] + turn * offset))
                wp.atomic_add(mass, b, base[0] + i, base[1] + j, base[2] + k, weight)
                wp.atomic_add(moment, b, base[0] + i, base[1] + j, base[2] + k, weight * (x[b, p] + moved * offset))


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    for (int far = 16; far > 0; far >>= 1)
        for (int a = 0; a < 3; ++a) value[a] += __shfl_xor_sync(0xffffffffu, value[a], far);
#endif
    return value;
""")
def sum_of_three(value: wp.vec3) -> wp.vec3:
    """``sum_of_team`` for three numbers."""
    ...


@wp.kernel(enable_backward=False)
def teams_to_places(
    teams: wp.array3d(dtype=int), weigh: int,
    reference: wp.array2d(dtype=wp.vec3), x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), C: wp.array2d(dtype=wp.mat33), F: wp.array2d(dtype=wp.mat33), natural: wp.array2d(dtype=wp.mat33),
    active: wp.array2d(dtype=int), volume: wp.array2d(dtype=float), initial: wp.array2d(dtype=wp.mat33), mu: wp.array2d(dtype=float), lam: wp.array2d(dtype=float),
    step: wp.array(dtype=float), density: wp.array2d(dtype=float), dx: float, corner: wp.array(dtype=wp.vec3i), lost: wp.array(dtype=int),
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float), moment: wp.array4d(dtype=wp.vec3),
):
    """``particles_to_places`` for teams of 32 threads. All particles of a team write to the same 27 nodes, see ``by_cell``.

    The mass of the nodes is the same in every substep, and is only added up to ``weigh`` them.
    """
    b, team, lane = wp.tid()
    leader = teams[b, team, 0]
    if leader < 0:
        return
    inv_dx = 1.0 / dx
    place = base_node(reference[b, leader], inv_dx)
    base = place - corner[b]
    if not fits(base, mass.shape[1], mass.shape[2], mass.shape[3]):
        lost[0] = 1
        return
    p = teams[b, team, lane]
    fx = wp.vec3(0.0)
    heavy = float(0.0)
    velocity = wp.vec3(0.0)
    at = wp.vec3(0.0)
    turn = wp.mat33(0.0)
    moved = wp.mat33(0.0)
    if p >= 0:
        fx = reference[b, p] * inv_dx - wp.vec3(float(place[0]), float(place[1]), float(place[2]))
        heavy = volume[b, p] * density[b, p]
        velocity = v[b, p]
        at = x[b, p]
        turn = C[b, p] - nominal_stress(F[b, p], closest_rotation(F[b, p]), natural[b, p], initial[b, p], mu[b, p], lam[b, p]) * (4.0 * inv_dx * inv_dx * step[b] / density[b, p])
        moved = F[b, p] * wp.inverse(natural[b, p])
    w = spline(fx)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                weight = heavy * w[i, 0] * w[j, 1] * w[k, 2]
                offset = (wp.vec3(float(i), float(j), float(k)) - fx) * dx
                push = weight * (velocity + turn * offset)
                spot = weight * (at + moved * offset)
                total = sum_of_three(push)
                total_at = sum_of_three(spot)
                if weigh != 0:
                    all_of_it = sum_of_three(wp.vec3(weight, 0.0, 0.0))
                    if lane == 0:
                        wp.atomic_add(mass, b, base[0] + i, base[1] + j, base[2] + k, all_of_it[0])
                if lane == 0:
                    wp.atomic_add(momentum, b, base[0] + i, base[1] + j, base[2] + k, total)
                    wp.atomic_add(moment, b, base[0] + i, base[1] + j, base[2] + k, total_at)


@wp.kernel(enable_backward=False)
def weigh_places(
    reference: wp.array2d(dtype=wp.vec3), active: wp.array2d(dtype=int), volume: wp.array2d(dtype=float), density: wp.array2d(dtype=float), dx: float, corner: wp.array(dtype=wp.vec3i),
    mass: wp.array4d(dtype=float),
):
    """Mass of the nodes, which is the same in every substep."""
    b, p = wp.tid()
    if active[b, p] == 0 or volume[b, p] == 0.0:
        return
    inv_dx = 1.0 / dx  # rounded as in ``teams_to_places``, for nodes of which particles hold next to nothing
    place = base_node(reference[b, p], inv_dx)
    base = place - corner[b]
    if not fits(base, mass.shape[1], mass.shape[2], mass.shape[3]):
        return
    heavy = volume[b, p] * density[b, p]
    w = spline(reference[b, p] * inv_dx - wp.vec3(float(place[0]), float(place[1]), float(place[2])))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                wp.atomic_add(mass, b, base[0] + i, base[1] + j, base[2] + k, heavy * w[i, 0] * w[j, 1] * w[k, 2])


def used_places(teams: torch.Tensor, reference: torch.Tensor, corner: torch.Tensor, dx: float) -> torch.Tensor:
    """Nodes (B, K, 3) of the window that the ``teams`` write to; -1 where a scene has fewer."""
    scene, team = (teams[..., 0] >= 0).nonzero(as_tuple=True)
    base = (reference[scene, teams[scene, team, 0].long()] * (1.0 / dx) - 0.5).long() - corner[scene]
    three = torch.arange(3, device=base.device)
    nodes = (base[:, None] + torch.cartesian_prod(three, three, three)).flatten(0, 1)
    nodes = torch.cat((scene.repeat_interleave(27)[:, None], nodes), 1).unique(dim=0)
    many = nodes[:, 0].bincount(minlength=len(teams))
    place = torch.arange(len(nodes), device=base.device) - (many.cumsum(0) - many)[nodes[:, 0]]
    used = torch.full((len(teams), int(many.max()), 3), -1, dtype=torch.int32, device=base.device)
    used[nodes[:, 0], place] = nodes[:, 1:].int()
    return used


def by_cell(reference: torch.Tensor, there: torch.Tensor, dx: float) -> torch.Tensor:
    """Teams (B, K, 32) of particles that write to the same nodes for the whole rollout; -1 where a team has room left."""
    batch, count = there.shape
    cell = (reference.nan_to_num(nan=0.0) * (1.0 / dx) - 0.5).long()  # as in ``base_node``
    cell = cell - torch.where(there[..., None], cell, 2**20).flatten(0, 1).amin(0)
    size = (torch.where(there[..., None], cell, 0).flatten(0, 1).amax(0) + 1).tolist()
    scene = torch.arange(batch, device=there.device)[:, None]
    key = (((scene * size[0] + cell[..., 0]) * size[1] + cell[..., 1]) * size[2] + cell[..., 2])[there]
    particle = torch.arange(count, device=there.device).expand(batch, count)[there]
    order = key.argsort(stable=True)
    _, number, many = torch.unique_consecutive(key[order], return_inverse=True, return_counts=True)
    first = many.cumsum(0) - many
    inside = torch.arange(len(order), device=there.device) - first[number]
    needed = (many + TEAM - 1) // TEAM
    team = (needed.cumsum(0) - needed)[number] + inside // TEAM
    owner = scene.expand(batch, count)[there][order]
    begin = torch.full((batch,), 2**62, device=there.device).scatter_reduce(0, owner, team, "amin")
    team = team - begin[owner]
    teams = torch.full((batch, int(team.max()) + 1, TEAM), -1, dtype=torch.int32, device=there.device)
    teams[owner, team, inside % TEAM] = particle[order].int()
    return teams


@wp.kernel
def update_places(
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float), moment: wp.array4d(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3), plane_point: wp.array(dtype=wp.vec3), plane_normal: wp.array(dtype=wp.vec3),
    s: Bodies, step: wp.array(dtype=float), substep: int, clock: wp.array(dtype=int), dx: float, heaviest: wp.array(dtype=float),
    plane_friction: wp.array(dtype=float), touched: wp.array4d(dtype=wp.vec2),
    viscosity: wp.array(dtype=float), particle_volume: float,
    velocity: wp.array4d(dtype=wp.vec3),
):
    """``update_grid`` with the contact where each node is now."""
    b, i, j, k = wp.tid()
    m = mass[b, i, j, k]
    if m <= 1.0e-12 * heaviest[b]:
        velocity[b, i, j, k] = wp.vec3(0.0)
        return
    node = moment[b, i, j, k] / m
    free = momentum[b, i, j, k] / m + step[b] * gravity[b]
    holding = touched[b, i, j, k]
    if holding[0] > 0.0:
        now = float(clock[0] + substep) * step[b]
        q = nearest_part(s, b, node, now)
        velocity[b, i, j, k] = pulled(
            free, body_velocity(s, b, q, node, now), normal_of(s, b, q, node, now), m * particle_volume, holding[0] / m,
            holding[1] / holding[0], viscosity[b], dx, step[b])
        return
    if wp.length_sq(plane_normal[b]) > 0.5 and wp.dot(node - plane_point[b], plane_normal[b]) <= ROUNDING * dx:
        velocity[b, i, j, k] = contact_velocity(free, plane_normal[b], plane_friction[b])
    else:
        velocity[b, i, j, k] = free


@wp.kernel(enable_backward=False)
def update_used_places(
    used: wp.array2d(dtype=wp.vec3i),
    momentum: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float), moment: wp.array4d(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3), plane_point: wp.array(dtype=wp.vec3), plane_normal: wp.array(dtype=wp.vec3),
    s: Bodies, step: wp.array(dtype=float), substep: int, clock: wp.array(dtype=int), dx: float, heaviest: wp.array(dtype=float),
    plane_friction: wp.array(dtype=float), touched: wp.array4d(dtype=wp.vec2),
    viscosity: wp.array(dtype=float), particle_volume: float,
    velocity: wp.array4d(dtype=wp.vec3),
):
    """``update_places`` for the nodes that the object uses. It leaves the sums empty for the next substep."""
    b, n = wp.tid()
    at = used[b, n]
    if at[0] < 0:
        return
    i = at[0]
    j = at[1]
    k = at[2]
    m = mass[b, i, j, k]
    if m <= 1.0e-12 * heaviest[b]:
        velocity[b, i, j, k] = wp.vec3(0.0)
    else:
        node = moment[b, i, j, k] / m
        free = momentum[b, i, j, k] / m + step[b] * gravity[b]
        holding = touched[b, i, j, k]
        if holding[0] > 0.0:
            now = float(clock[0] + substep) * step[b]
            q = nearest_part(s, b, node, now)
            velocity[b, i, j, k] = pulled(
                free, body_velocity(s, b, q, node, now), normal_of(s, b, q, node, now), m * particle_volume, holding[0] / m,
                holding[1] / holding[0], viscosity[b], dx, step[b])
        elif wp.length_sq(plane_normal[b]) > 0.5 and wp.dot(node - plane_point[b], plane_normal[b]) <= ROUNDING * dx:
            velocity[b, i, j, k] = contact_velocity(free, plane_normal[b], plane_friction[b])
        else:
            velocity[b, i, j, k] = free
    momentum[b, i, j, k] = wp.vec3(0.0)
    moment[b, i, j, k] = wp.vec3(0.0)
    touched[b, i, j, k] = wp.vec2(0.0, 0.0)


@wp.kernel
def move_with_reference(
    x: wp.array2d(dtype=wp.vec3), F: wp.array2d(dtype=wp.mat33), natural: wp.array2d(dtype=wp.mat33), active: wp.array2d(dtype=int),
    v: wp.array2d(dtype=wp.vec3), C: wp.array2d(dtype=wp.mat33),
    step: wp.array(dtype=float), mu: wp.array2d(dtype=float), yield_stress: wp.array2d(dtype=float), viscosity: wp.array(dtype=float), dx: float, upper: wp.vec3,
    x_out: wp.array2d(dtype=wp.vec3), F_out: wp.array2d(dtype=wp.mat33), natural_out: wp.array2d(dtype=wp.mat33),
):
    b, p = wp.tid()
    if active[b, p] == 0:
        x_out[b, p] = x[b, p]
        F_out[b, p] = F[b, p]
        natural_out[b, p] = natural[b, p]
        return
    moved = x[b, p] + step[b] * v[b, p]
    x_out[b, p] = wp.vec3(
        wp.clamp(moved[0], 2.0 * dx, upper[0]), wp.clamp(moved[1], 2.0 * dx, upper[1]), wp.clamp(moved[2], 2.0 * dx, upper[2]))
    stretched = F[b, p] + step[b] * C[b, p] * natural[b, p]
    if yield_stress[b, p] < ELASTIC:
        kept = yielded(stretched, closest_rotation(stretched), mu[b, p], yield_stress[b, p], viscosity[b], step[b])
        F_out[b, p] = kept
        natural_out[b, p] = natural[b, p] * wp.inverse(stretched) * kept
    else:
        F_out[b, p] = stretched
        natural_out[b, p] = natural[b, p]


@wp.kernel(enable_backward=False)
def gather_and_move(
    reference: wp.array2d(dtype=wp.vec3), x: wp.array2d(dtype=wp.vec3), F: wp.array2d(dtype=wp.mat33), natural: wp.array2d(dtype=wp.mat33), active: wp.array2d(dtype=int),
    velocity: wp.array4d(dtype=wp.vec3), corner: wp.array(dtype=wp.vec3i), step: wp.array(dtype=float), dx: float, upper: wp.vec3,
    x_out: wp.array2d(dtype=wp.vec3), v_out: wp.array2d(dtype=wp.vec3), C_out: wp.array2d(dtype=wp.mat33), F_out: wp.array2d(dtype=wp.mat33),
):
    """``gather_velocity`` and ``move_with_reference`` for elastic objects, whose natural shape does not change."""
    b, p = wp.tid()
    if active[b, p] == 0:
        x_out[b, p] = x[b, p]
        F_out[b, p] = F[b, p]
        return
    inv_dx = 1.0 / dx
    place = base_node(reference[b, p], inv_dx)
    base = place - corner[b]
    new_v = wp.vec3(0.0)
    new_C = wp.mat33(0.0)
    if fits(base, velocity.shape[1], velocity.shape[2], velocity.shape[3]):
        fx = reference[b, p] * inv_dx - wp.vec3(float(place[0]), float(place[1]), float(place[2]))
        w = spline(fx)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    g = w[i, 0] * w[j, 1] * w[k, 2] * velocity[b, base[0] + i, base[1] + j, base[2] + k]
                    new_v += g
                    new_C += wp.outer(g, wp.vec3(float(i), float(j), float(k)) - fx)
        new_C = new_C * (4.0 * inv_dx)
    v_out[b, p] = new_v
    C_out[b, p] = new_C
    moved = x[b, p] + step[b] * new_v
    x_out[b, p] = wp.vec3(
        wp.clamp(moved[0], 2.0 * dx, upper[0]), wp.clamp(moved[1], 2.0 * dx, upper[1]), wp.clamp(moved[2], 2.0 * dx, upper[2]))
    F_out[b, p] = F[b, p] + step[b] * new_C * natural[b, p]


@wp.func
def cofactors(F: wp.mat33, G: wp.mat33):
    """The cofactor matrix of ``F``, made of products of two entries, with one of the two from ``G``."""
    a, b, c = F[0], F[1], F[2]
    p, q, r = G[0], G[1], G[2]
    return 0.5 * wp.matrix_from_rows(wp.cross(b, r) + wp.cross(q, c), wp.cross(c, p) + wp.cross(r, a), wp.cross(a, q) + wp.cross(p, b))


@wp.kernel(enable_backward=False)
def take_shape(F: wp.array2d(dtype=wp.mat33), active: wp.array2d(dtype=int), turn: wp.array2d(dtype=wp.mat33), spin: wp.array2d(dtype=wp.mat33)):
    """The rotation of each particle, and what turns the skew part of a change of ``F`` into a change of that rotation."""
    b, p = wp.tid()
    if active[b, p] == 0:
        return
    R = closest_rotation(F[b, p])
    S = wp.transpose(R) * F[b, p]
    sums = wp.trace(S) * wp.identity(n=3, dtype=float) - 0.5 * (S + wp.transpose(S))
    turn[b, p] = R
    spin[b, p] = cofactors(sums, sums) / wp.max(wp.abs(wp.determinant(sums)), 0.01)


@wp.kernel(enable_backward=False)
def answer_of_teams(
    teams: wp.array3d(dtype=int), reference: wp.array2d(dtype=wp.vec3), F: wp.array2d(dtype=wp.mat33), natural: wp.array2d(dtype=wp.mat33),
    turn: wp.array2d(dtype=wp.mat33), spin: wp.array2d(dtype=wp.mat33), volume: wp.array2d(dtype=float), mu: wp.array2d(dtype=float), lam: wp.array2d(dtype=float),
    dx: float, corner: wp.array(dtype=wp.vec3i), u: wp.array4d(dtype=wp.vec3), force: wp.array4d(dtype=wp.vec3),
):
    """Forces with which the material answers when the nodes are moved by ``u``, for teams as in ``teams_to_places``."""
    b, team, lane = wp.tid()
    leader = teams[b, team, 0]
    if leader < 0:
        return
    inv_dx = 1.0 / dx
    place = base_node(reference[b, leader], inv_dx)
    base = place - corner[b]
    if not fits(base, u.shape[1], u.shape[2], u.shape[3]):
        return
    p = teams[b, team, lane]
    fx = wp.vec3(0.0)
    answer = wp.mat33(0.0)
    if p >= 0:
        fx = reference[b, p] * inv_dx - wp.vec3(float(place[0]), float(place[1]), float(place[2]))
    w = spline(fx)
    if p >= 0:
        slope = wp.mat33(0.0)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    slope += wp.outer(w[i, 0] * w[j, 1] * w[k, 2] * u[b, base[0] + i, base[1] + j, base[2] + k], wp.vec3(float(i), float(j), float(k)) - fx)
        f = F[b, p]
        R = turn[b, p]
        change = (4.0 * inv_dx) * slope * natural[b, p]
        twist = wp.transpose(R) * change
        axis = spin[b, p] * wp.vec3(twist[2, 1] - twist[1, 2], twist[0, 2] - twist[2, 0], twist[1, 0] - twist[0, 1])
        cofactor = cofactors(f, f)
        stress = 2.0 * mu[b, p] * (change - R * wp.skew(axis)) + (lam[b, p] * wp.ddot(cofactor, change)) * cofactor \
            + (2.0 * lam[b, p] * (wp.determinant(f) - 1.0)) * cofactors(f, change)
        answer = (volume[b, p] * 4.0 * inv_dx) * stress * wp.transpose(natural[b, p])
    for i in range(3):
        for j in range(3):
            for k in range(3):
                total = sum_of_three(w[i, 0] * w[j, 1] * w[k, 2] * (answer * (wp.vec3(float(i), float(j), float(k)) - fx)))
                if lane == 0:
                    wp.atomic_add(force, b, base[0] + i, base[1] + j, base[2] + k, total)


@wp.kernel(enable_backward=False)
def shake_places(
    used: wp.array2d(dtype=wp.vec3i), mass: wp.array4d(dtype=float), shrink: wp.array(dtype=float), force: wp.array4d(dtype=wp.vec3), u: wp.array4d(dtype=wp.vec3),
    above: wp.array(dtype=float), below: wp.array(dtype=float),
):
    """The accelerations by those forces are the next motion."""
    b, n = wp.tid()
    at = used[b, n]
    if at[0] < 0:
        return
    m = mass[b, at[0], at[1], at[2]]
    now = u[b, at[0], at[1], at[2]]
    f = force[b, at[0], at[1], at[2]]
    force[b, at[0], at[1], at[2]] = wp.vec3(0.0)
    if m <= 0.0:
        u[b, at[0], at[1], at[2]] = wp.vec3(0.0)
        return
    wp.atomic_add(above, b, wp.dot(now, f))
    wp.atomic_add(below, b, m * wp.dot(now, now))
    u[b, at[0], at[1], at[2]] = f * (shrink[b] / m)


@wp.kernel(enable_backward=False)
def compare_shaking(above: wp.array(dtype=float), below: wp.array(dtype=float), shrink: wp.array(dtype=float)):
    """One over the square of the frequency found, which also keeps the motion at its size."""
    b = wp.tid()
    if above[b] > 0.0:
        shrink[b] = below[b] / above[b]
    above[b] = 0.0
    below[b] = 0.0


class _ReferenceState(_State):
    SHAPES = (*_State.SHAPES, ("natural", wp.mat33))


class _HeldState(_ReferenceState):
    SHAPES = (*_ReferenceState.SHAPES, ("one", wp.vec4), ("other", wp.vec4))  # springs of the friction, and the parts they belong to


class ReferenceRollout(_Rollout):
    State = _ReferenceState
    modules = (*_Rollout.modules, __name__)
    variant = None  # room in the lists of particles that may meet now
    shaking = None  # fastest vibration of the nodes found so far
    others = None
    spare = 0.0  # metres by which two particles may come closer before the lists are made anew

    def begin(self, x0, moving, start):
        self.reference = (x0 - self.origin[:, None]).contiguous()
        self.teams = wp.from_torch(by_cell(self.reference, self.active_mask & (wp.to_torch(self.volume) > 0), self.config.dx).contiguous(), dtype=wp.int32)
        mask, dx = self.active_mask[..., None], self.config.dx
        big = torch.tensor(torch.inf, device=x0.device)
        first = torch.floor(torch.where(mask, self.reference, big).amin(1) / dx) - 1
        last = torch.floor(torch.where(mask, self.reference, -big).amax(1) / dx) + 3
        size = [min(WINDOW_STEP * math.ceil(need / WINDOW_STEP), full) for need, full in zip((last - first).amax(0).tolist(), self.shape)]
        room = torch.tensor([full - part for full, part in zip(self.shape, size)], device=x0.device)
        self.fixed_window = first.clamp_min(0).minimum(room).int(), tuple(size)
        state = *super().begin(x0, moving, start), start.contiguous()
        if self.config.body_contact == "push":
            self.State = _HeldState
            state = *state, *(x0.new_zeros(*x0.shape[:2], 4) for _ in range(2))
        return state

    def parts(self, mu, lam):
        return *super().parts(mu, lam), (self.reference, wp.vec3)

    def room(self):
        """States for a forward run. They share the natural shape where nothing flows."""
        states = super().room()
        if bool((wp.to_torch(self.yield_stress) >= ELASTIC).all()):
            for state in states[1:]:
                state.natural = states[0].natural
        return states

    def around(self, frame, x, v):
        return self.fixed_window

    def steady_steps(self, state, mu, lam, usual):
        """The step (B list, seconds) with which each scene stays calm, from how stiff its shape is now.

        A step may be no longer than 2 over the fastest vibration of the nodes. That vibration is what remains when the
        stiffness is applied to any motion again and again. It is followed from frame to frame. Of this step ``CALM`` is
        used, and never more than of that of the shape without stress: what is pressed softens, but may spring back within
        the frame.
        What flows is not covered by this, and keeps its ``usual`` step, as does everything on the CPU.
        """
        flows = ((self.yield_values < ELASTIC) & self.active_mask).any(1).tolist()
        if all(flows) or not wp.get_device(self.device).is_cuda:
            return usual
        dx, device = self.config.dx, self.device
        if self.shaking is None:
            self.look(self.fixed_window)
            make = lambda dtype, shape: wp.zeros(shape, dtype=dtype, device=device)
            torch_device = self.reference.device
            u = torch.randn(self.batch, *self.window, 3, device=torch_device, generator=torch.Generator(torch_device).manual_seed(0))
            heavy = make(wp.float32, (self.batch, *self.window))
            reference = wp.from_torch(self.reference, dtype=wp.vec3)
            wp.launch(weigh_places, dim=(self.batch, self.writers), device=device, inputs=[reference, self.active, self.volume, self.density, dx, self.corner], outputs=[heavy])
            used = used_places(wp.to_torch(self.teams), self.reference, self.fixed_window[0].long(), dx)
            self.shaking = (wp.clone(wp.from_torch(u.contiguous(), dtype=wp.vec3)), make(wp.vec3, heavy.shape), heavy, reference, wp.from_torch(used.contiguous(), dtype=wp.vec3i),
                            make(wp.mat33, (self.batch, self.count)), make(wp.mat33, (self.batch, self.count)), make(wp.float32, self.batch), make(wp.float32, self.batch), wp.full(self.batch, 1.0, dtype=wp.float32, device=device))
            self.longest = self.shake(torch.eye(3, device=torch_device).expand_as(state[3]), state[4], mu, lam, SEARCH)
        calm = self.shake(state[3], state[4], mu, lam, FOLLOW).minimum(self.longest)
        return [old if flow or not math.isfinite(new) else new for new, old, flow in zip(calm.tolist(), usual, flows)]

    def shake(self, F, natural, mu, lam, rounds):
        """``CALM`` of the longest steady step (B,) of the shape ``F``, after so many ``rounds`` of looking for its fastest vibration."""
        dx, device = self.config.dx, self.device
        u, force, heavy, reference, used, turn, spin, above, below, shrink = self.shaking
        F, natural = (wp.from_torch(value.contiguous(), dtype=wp.mat33) for value in (F, natural))
        mu, lam = (wp.from_torch(value.contiguous(), dtype=wp.float32) for value in (mu, lam))
        wp.launch(take_shape, dim=(self.batch, self.writers), device=device, inputs=[F, self.active], outputs=[turn, spin])
        for _ in range(rounds):
            wp.launch_tiled(answer_of_teams, dim=self.teams.shape[:2], block_dim=TEAM, device=device,
                            inputs=[self.teams, reference, F, natural, turn, spin, self.volume, mu, lam, dx, self.corner, u], outputs=[force])
            wp.launch(shake_places, dim=used.shape, device=device, inputs=[used, heavy, shrink, force, u, above, below])
            wp.launch(compare_shaking, dim=self.batch, device=device, inputs=[above, below, shrink])
        return CALM * 2.0 * wp.to_torch(shrink).clamp_min(1e-20).sqrt()

    def meet(self, x, v, step):
        """List the particles that may touch each other in the next substeps, for ``push_apart``.

        A pair is listed if it could meet at one and a half times the speed at which it moves now. Most pairs near
        each other move together, so the lists stay short, while the search itself has to look much farther.
        """
        c = self.config
        if not c.self_contact:
            return
        if self.others is None:
            volume = wp.to_torch(self.volume)
            self.there = self.active_mask & (volume > 0)
            self.widest = 1.2 * float((volume * self.there).max() * c.particle_volume_m3) ** (1 / 3)
            self.others = wp.zeros((self.batch, self.count, LISTED), dtype=wp.int32, device=self.device)
            self.count_of = wp.zeros((self.batch, self.count), dtype=wp.int32, device=self.device)
            self.met = wp.zeros((self.batch, self.count), dtype=wp.int32, device=self.device)
            self.most = wp.zeros(1, dtype=wp.int32, device=self.device)
            self.neighbourhood = wp.from_torch(self.reference, dtype=wp.vec3)
            # Scenes lie far from each other.
            self.shift = 100.0 * torch.arange(self.batch, device=x.device)[:, None, None] * torch.tensor([1.0, 0.0, 0.0], device=x.device)
        mask = self.there[..., None]
        drift = (v * mask).sum(1) / mask.sum(1).clamp_min(1)
        fastest = float(((v - drift[:, None]) * mask).norm(dim=-1).max())
        ahead = 1.5 * MEET_SUBSTEPS * float(wp.to_torch(step).max())
        # The lists hold while no two particles can have come closer by the room they were made with. Fast scenes would
        # need too much room, and are searched every time, for the pairs that are quick enough to meet.
        closer = 2 * fastest * ahead
        if self.spare:
            gone = (x - self.listed_at) * mask
            gone = gone - (gone.sum(1) / mask.sum(1).clamp_min(1))[:, None]
            if closer + 2 * float((gone * mask).norm(dim=-1).max()) <= self.spare:
                return
        room = max(2 * closer, SPARE_M)
        self.spare = room if self.widest + room <= FARTHEST_M else 0.0
        self.listed_at = x.clone()
        reach = self.widest + self.spare if self.spare else min(self.widest + closer, FARTHEST_M) if math.isfinite(fastest) else FARTHEST_M
        # Particles in the order of their cells, and where each cell starts. Those that cannot touch come last. Not
        # Warp's own HashGrid: in version 1.8.1 a run after one that built it fails with an illegal memory access.
        points = (x + self.shift).flatten(0, 1).contiguous()
        x_cell, y_cell, z_cell = (points / reach).floor().long().remainder(CELLS).unbind(1)
        cell = ((x_cell * CELLS + y_cell) * CELLS + z_cell).masked_fill(~self.there.flatten(), CELLS**3)
        order = cell.argsort()
        starts = torch.cat((cell.new_zeros(1), torch.bincount(cell, minlength=CELLS**3 + 1).cumsum(0)))
        table = wp.from_torch(starts.int(), dtype=wp.int32), wp.from_torch(order.int(), dtype=wp.int32), reach, wp.from_torch(points, dtype=wp.vec3), wp.from_torch(points[order].contiguous(), dtype=wp.vec3)
        while True:
            self.most.zero_()
            wp.launch(find_meeting, dim=(self.batch, self.writers), device=self.device, record_tape=False, inputs=[
                *table, wp.from_torch(v.contiguous(), dtype=wp.vec3), wp.from_torch(drift.contiguous(), dtype=wp.vec3), self.neighbourhood,
                self.volume, self.active, self.widest, fastest, ahead, self.spare, NEIGHBOURS * c.dx, self.others, self.count_of, self.most])
            most, room = int(self.most.numpy()[0]), self.others.shape[2]
            if most <= room:
                break
            self.others = wp.zeros((self.batch, self.count, 2 * most), dtype=wp.int32, device=self.device)
        self.variant = room if most else None

    def _grids(self, grad):
        momentum, mass, velocity, touched = super()._grids(grad)
        if not grad and wp.get_device(self.device).is_cuda:
            wp.launch(weigh_places, dim=(self.batch, self.writers), device=self.device, record_tape=False, inputs=[
                wp.from_torch(self.reference, dtype=wp.vec3), self.active, self.volume, self.density, self.config.dx, self.corner], outputs=[mass])
            self.used = wp.from_torch(used_places(wp.to_torch(self.teams), self.reference, self.fixed_window[0].long(), self.config.dx).contiguous(), dtype=wp.vec3i)
        pushed = wp.zeros((self.batch, self.count), dtype=wp.vec3, device=self.device, requires_grad=grad)
        return momentum, mass, velocity, wp.zeros_like(momentum, requires_grad=grad), pushed, wp.zeros_like(pushed, requires_grad=grad), touched

    @staticmethod
    def clear(grids):
        momentum, mass, _, moment, _, _, touched = grids
        for sums in (momentum, mass, moment, touched):
            sums.zero_()

    def refresh(self, grids):
        """``clear`` for a forward run. On the GPU ``update_used_places`` has done it, and the mass stays as ``_grids`` weighed it."""
        if not wp.get_device(self.device).is_cuda:
            self.clear(grids)

    def step(self, before, after, grids, material, step, bodies, substep, grouped=False, tape=None):
        c, (momentum, mass, velocity, moment, pushed, held, touched), (mu, lam, density, yield_stress, reference) = self.config, grids, material
        teams = grouped and wp.get_device(self.device).is_cuda
        if bodies.count and c.body_contact != "push":
            wp.launch(mark_touched_places, dim=(self.batch, self.writers), device=self.device, inputs=[
                constant(before.x), constant(reference), self.active, bodies, step, substep, self.clock, c.dx, self.volume, density, yield_stress, self.corner, c.particle_volume_m3], outputs=[touched])
        flying = before.v
        if self.variant is not None:
            flying = pushed
            count = lambda: wp.launch(count_meeting, dim=(self.batch, self.writers), device=self.device, record_tape=False, inputs=[
                self.others, self.count_of, before.x, before.v, self.volume, step, c.particle_volume_m3], outputs=[self.met])
            count()
            wp.launch(push_apart, dim=(self.batch, self.writers), device=self.device, inputs=[
                self.others, self.count_of, self.met, before.x, before.v, self.volume, density, self.plane_friction, step, c.particle_volume_m3], outputs=[pushed])
            if tape is not None:
                tape.record_func(count, [before.x, before.v, pushed])  # on the way back, the counts of this substep are needed again
        if c.body_contact == "push":
            wp.launch(push_off_bodies, dim=(self.batch, self.count), device=self.device, inputs=[
                before.x, before.v, flying, before.one, before.other, self.active, self.volume, c.particle_volume_m3, bodies, step, substep, self.clock, c.body_friction],
                outputs=[held, after.one, after.other])
            flying = held
        values = [reference, before.x, flying, before.C, before.F, before.natural, self.active, self.volume, self.initial, mu, lam, step, density, c.dx, self.corner, self.lost]
        if teams:
            wp.launch_tiled(teams_to_places, dim=self.teams.shape[:2], block_dim=TEAM, device=self.device,
                            inputs=[self.teams, int(tape is not None), *values], outputs=[momentum, mass, moment], record_tape=False)
            if tape is not None:
                tape.record_launch(particles_to_places, (self.batch, self.writers), 0, values, [momentum, mass, moment], self.device, block_dim=256)
        else:
            wp.launch(particles_to_places, dim=(self.batch, self.writers), device=self.device, inputs=values, outputs=[momentum, mass, moment])
        sums = [momentum, mass, moment, self.gravity, self.plane_point, self.plane_normal, bodies, step, substep, self.clock, c.dx, self.heaviest,
                self.plane_friction, touched, self.viscosity, c.particle_volume_m3]
        if teams and tape is None:
            wp.launch(update_used_places, dim=self.used.shape, device=self.device, inputs=[self.used, *sums], outputs=[velocity])
        else:
            wp.launch(update_places, dim=(self.batch, *self.window), device=self.device, inputs=sums, outputs=[velocity])
        if before.natural.ptr == after.natural.ptr:
            wp.launch(gather_and_move, dim=(self.batch, self.count), device=self.device, inputs=[
                reference, before.x, before.F, before.natural, self.active, velocity, self.corner, step, c.dx, self.upper], outputs=[after.x, after.v, after.C, after.F])
            return
        by_teams = tape is not None and teams
        wp.launch(gather_velocity, dim=(self.batch, self.count), device=self.device, record_tape=not by_teams,
                  inputs=[reference, self.active, velocity, c.dx, self.corner], outputs=[after.v, after.C])
        if by_teams:
            tape.record_func(lambda: self._gather_back(reference, after, velocity), [reference, velocity, after.v, after.C])
        wp.launch(move_with_reference, dim=(self.batch, self.count), device=self.device, inputs=[
            before.x, before.F, before.natural, self.active, after.v, after.C, step, mu, yield_stress, self.viscosity, c.dx, self.upper],
            outputs=[after.x, after.F, after.natural])
