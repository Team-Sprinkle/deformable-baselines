"""Contact between particles that do not share grid nodes: parts of one object that meet, and different objects.

It is the contact between material points of BladeMaster (arXiv 2609.27342, equations 10, 11 and 13). Particles that are
close now, but are not held apart by the material between them, push each other like balls, and each passes its push on to
its own nodes. Friction here has no memory of where a contact began: it slows sliding, but does not hold for ever. The
paper gives neither the size of the balls nor which particles are neighbours; see ``ball``, NEIGHBOURS.

Different objects of a scene are rows of their own in the arrays of the solver, each with its own grid. ``scene_of`` tells
which rows belong together. Nothing but this contact passes between them. Balls would make their surfaces rough, and what
lies on another object would slide into the hollows between its particles. Objects therefore push each other along the
normals of their surfaces, which are found in the first frame and follow the deformation, see ``facing``. Where there is
no clear surface, as on a sheet of one layer, it is the line between the particles again. Friction between objects
remembers how far each particle has been drawn from where it began to touch, so that what lies on a slope stays there.

Objects that lie on each other in the first frame may also be bonded, see ``bonded_pairs`` and ``join_objects``. Where the
bond lies, the nodes of both objects take the same velocity, as if they were one, as long as that takes no more force
than the bond bears. Beyond that they slip, and the bond loses its strength for good over ``SceneMPMConfig.bond_opening_m``.

A particle may belong to several objects, to each by a share. It then has a copy in the row of each, with that share of its
mass, and moves with the mean of their velocities, see ``combine_copies``. Its first copy, in the object with the largest
share, stands for it where surfaces meet. Two particles push each other by how little their shares are alike, so that a
doubt about one object does not blow it up.

An object may be held where it was in the first frame, as a table is, by a spring for each unit of its mass, see
``hold_in_place``. Without one it is free, and with a stiff one it does not move, whatever pushes or pulls it.

What is known never to move need not be simulated at all. Such ``Still`` points only push off and rub what comes to them.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import warp as wp

MEET_SUBSTEPS = 32  # after so many substeps, look again for particles that are near each other
NEIGHBOURS = 2.0  # cells; what was closer in the first frame shares nodes and is held apart by its stiffness
FARTHEST_M = 0.012  # looking farther for particles that may meet soon would cost too much
SPARE_M = 0.002  # least room in the lists of particles that may meet
CELLS = 64  # in each direction of the table in which particles look for others; farther ones start over at 0
LISTED = 32  # others that each particle has room for at first
AROUND = 2.5  # particle widths within which the others of an object tell where its surface faces
SURFACE = 0.15  # how one-sided these others must lie, over that distance, to speak of a surface
FLATTER = 8.0  # power of its one-sidedness by which a surface counts less
FACE = 0.3  # how one-sided a flat face is
BESIDE = 0.8  # widths by which two particles may lie beside each other and still be opposite; half a diagonal is 0.71
HOLD = 0.25  # stiffness of the friction spring between objects, over the most that one substep can take
LIGHTEST = 1.0e-3  # mass of a node that takes part in a bond, over the heaviest density; less would make slopes endless
GONE = 7.0  # a bond that has opened by so many times ``bond_opening_m`` has less than a thousandth of its strength, and is none
PARTNERS = 4  # nearest particles of other objects among which a bond is looked for
COPIES = 2  # objects that one particle may belong to at a time
NO_ONE = 1.0e9  # a distance at which no neighbours are left within one object


# What the bonds need on every node: gripped, bears, every, fixed, need, holds, joined, slip. See ``Meeting.join``.
BOND_GRIDS = (wp.float32, wp.float32, wp.float32, wp.float32, wp.vec4, wp.vec2, wp.vec3, wp.vec3)


def constant(array: wp.array) -> wp.array:
    """The same memory, through which no gradient passes."""
    return wp.array(ptr=array.ptr, dtype=array.dtype, shape=array.shape, strides=array.strides, device=array.device, copy=False)


@wp.func
def burden(hold: wp.array2d(dtype=float), b: int, p: int, step: wp.array(dtype=float)):
    """How many times heavier a particle is for others because it is held."""
    return 1.0 + step[b] * step[b] * hold[b, p]


@wp.kernel
def hold_in_place(
    x: wp.array2d(dtype=wp.vec3), flying: wp.array2d(dtype=wp.vec3), lie: wp.array(dtype=wp.vec3), first_at: wp.array2d(dtype=wp.vec3), hold: wp.array2d(dtype=float), step: wp.array(dtype=float),
    v_out: wp.array2d(dtype=wp.vec3),
):
    """Velocities after a spring of ``hold`` 1/s2 has pulled back to the first frame, which is steady however stiff it is."""
    b, p = wp.tid()
    v_out[b, p] = (flying[b, p] - (x[b, p] + lie[b] - first_at[b, p]) * (step[b] * hold[b, p])) / (1.0 + step[b] * step[b] * hold[b, p])


@wp.func
def ball(volume: float, particle_volume: float):
    """Radius of a particle as wide as the cube of its volume."""
    return 0.5 * wp.pow(volume * particle_volume, 1.0 / 3.0)


@wp.func
def pressed_apart(n: wp.vec3, relative: wp.vec3, push: float, friction: float):
    """Change of the velocity between two that are pushed apart by ``push`` along ``n`` and rub meanwhile."""
    sliding = relative - wp.dot(relative, n) * n
    speed = wp.sqrt(wp.dot(sliding, sliding) + 1.0e-12)
    return push * n - sliding * (wp.min(friction * push, speed) / speed)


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
    return part * pressed_apart(n, relative, overlap / step, friction)


@wp.func
def around_table(at: float):
    """Number of a cell in one direction of the table. What lies before its start comes around from the end."""
    rest = wp.mod(wp.floor(at), float(CELLS))
    if rest < 0.0:
        rest += float(CELLS)
    return int(rest)


@wp.func
def cell_of(at: wp.vec3):
    """Number of the cell of the table that the place ``at``, in cells, belongs to."""
    return (around_table(at[0]) * CELLS + around_table(at[1])) * CELLS + around_table(at[2])


@wp.kernel(enable_backward=False)
def find_meeting(
    starts: wp.array(dtype=int), sorted_ids: wp.array(dtype=int), width: float, points: wp.array(dtype=wp.vec3), sorted_points: wp.array(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), drift: wp.array(dtype=wp.vec3), reference: wp.array2d(dtype=wp.vec3), volume: wp.array2d(dtype=float),
    active: wp.array2d(dtype=int), widest: float, fastest: float, ahead: float, spare: float, neighbours: float,
    scene_of: wp.array(dtype=int), others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int), most: wp.array(dtype=int),
):
    """List for each particle those that were no neighbours and could touch it within the time ``ahead``, or, with
    ``spare`` room, before the two have come closer by that. Particles of another object of the scene are never neighbours.

    A particle is listed by its number in the whole batch.
    """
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
                row = other // count
                if scene_of[row] != scene_of[b]:
                    continue
                q = other % count
                if row != b or wp.length_sq(reference[b, q] - reference[b, p]) > neighbours * neighbours:
                    near = widest + wp.length(v[row, q] - v[b, p]) * ahead
                    if spare > 0.0:
                        near = reach
                    if apart < near * near:
                        if found < others.shape[2]:
                            others[b, p, found] = other
                        found += 1
    count_of[b, p] = wp.min(found, others.shape[2])
    if found > 0:
        wp.atomic_max(most, 0, found)


@wp.kernel(enable_backward=False)
def find_surface(
    starts: wp.array(dtype=int), sorted_ids: wp.array(dtype=int), width: float, points: wp.array(dtype=wp.vec3),
    active: wp.array2d(dtype=int), volume: wp.array2d(dtype=float), particle_volume: float, scene_of: wp.array(dtype=int),
    surface: wp.array2d(dtype=wp.vec4), nearest: wp.array2d(dtype=float),
):
    """Where the surface of its object faces at each particle, with how one-sided the object lies there: 0 inside, more
    on an edge than on a face. Also the distance to the nearest particle of another object."""
    b, p = wp.tid()
    count = volume.shape[1]
    nearest[b, p] = NO_ONE
    if active[b, p] == 0 or volume[b, p] == 0.0:
        return
    at = points[b * count + p]
    out = wp.vec3(0.0)
    weight = float(0.0)
    close = float(NO_ONE)
    for near_cell in range(27):
        cell = cell_of(at / width + wp.vec3(float(near_cell // 9 - 1), float(near_cell // 3 % 3 - 1), float(near_cell % 3 - 1)))
        for place in range(starts[cell], starts[cell + 1]):
            other = sorted_ids[place]
            row = other // count
            away = at - points[other]
            distance = wp.length(away)
            if scene_of[row] != scene_of[b] or distance >= width:
                continue
            if row == b:
                out += away * volume[row, other % count]
                weight += volume[row, other % count]
            else:
                close = wp.min(close, distance)
    size = wp.length(out)
    if size > 0.0:
        out = out / size
    surface[b, p] = wp.vec4(out[0], out[1], out[2], size / wp.max(weight * width, 1.0e-20))
    nearest[b, p] = close


@wp.func
def faces(surface: wp.vec4, F: wp.mat33):
    """Normal of a surface that has been deformed by ``F``."""
    n = wp.transpose(wp.inverse(F)) * wp.vec3(surface[0], surface[1], surface[2])
    return n / wp.max(wp.length(n), 1.0e-12)


@wp.func
def facing(one: wp.vec4, two: wp.vec4, F_one: wp.mat33, F_two: wp.mat33, apart: wp.vec3):
    """Direction in which the first of two particles of different objects is pushed: between the normals of both surfaces.

    Where the edges of two objects lie on each other, both normals lean outward, and only what they share remains. The
    flatter surface counts far more, as an edge on a face has no normal of its own. A surface that looks away from the
    other particle does not count.
    """
    n = wp.vec3(0.0)
    weight = float(0.0)
    if two[3] > SURFACE:
        m = faces(two, F_two)
        if wp.dot(m, apart) > 0.0:
            n += m * wp.pow(SURFACE / two[3], FLATTER)
            weight += wp.pow(SURFACE / two[3], FLATTER)
    if one[3] > SURFACE:
        m = faces(one, F_one)
        if wp.dot(m, apart) < 0.0:
            n -= m * wp.pow(SURFACE / one[3], FLATTER)
            weight += wp.pow(SURFACE / one[3], FLATTER)
    size = wp.length(n)
    if size > 0.1 * weight:  # two that face the same way have nothing to do with a contact between them
        return n / size
    return apart / wp.max(wp.length(apart), 1.0e-9)


@wp.func
def overlap_of(apart: wp.vec3, relative: wp.vec3, n: wp.vec3, widths: float, skins: float, step: float):
    """How far two particles of different objects are into each other along ``n`` after this step; 0 if they are not opposite."""
    along = wp.dot(apart, n)
    if wp.length(apart - along * n) >= BESIDE * widths:
        return 0.0
    return wp.max(skins - (along + wp.min(step * wp.dot(relative, n), 0.0)), 0.0)


@wp.func
def bonded_still(one_area: float, one_worn: float, two_area: float, two_worn: float, opening: float):
    """Whether a bond holds two particles, also against being pressed together. Contact then has nothing to do."""
    return one_area > 0.0 and two_area > 0.0 and one_worn < opening and two_worn < opening


@wp.kernel
def combine_copies(
    copies: wp.array3d(dtype=int), share: wp.array2d(dtype=float), v: wp.array2d(dtype=wp.vec3), C: wp.array2d(dtype=wp.mat33),
    v_out: wp.array2d(dtype=wp.vec3), C_out: wp.array2d(dtype=wp.mat33),
):
    """The motion of a particle that several objects share."""
    b, p = wp.tid()
    mean = wp.vec3(0.0)
    slope = wp.mat33(0.0)
    for k in range(COPIES):
        other = copies[b, p, k]
        if other >= 0:
            row = other // v.shape[1]
            q = other % v.shape[1]
            mean += share[row, q] * v[row, q]
            slope += share[row, q] * C[row, q]
    v_out[b, p] = mean
    C_out[b, p] = slope


@wp.func
def unlike(copies: wp.array3d(dtype=int), share: wp.array2d(dtype=float), b: int, p: int, row: int, q: int):
    """0 for two particles that belong to the same objects by the same shares, 1 if they have none in common."""
    count = share.shape[1]
    common = float(0.0)
    one = float(0.0)
    two = float(0.0)
    for k in range(COPIES):
        mine = copies[b, p, k]
        if mine >= 0:
            a = share[mine // count, mine % count]
            one += a * a
            for m in range(COPIES):
                other = copies[row, q, m]
                if other >= 0 and other // count == mine // count:
                    common += a * share[other // count, other % count]
        its = copies[row, q, k]
        if its >= 0:
            c = share[its // count, its % count]
            two += c * c
    return 1.0 - common / wp.sqrt(wp.max(one * two, 1.0e-20))


@wp.kernel(enable_backward=False)
def count_meeting(
    lead: wp.array2d(dtype=int), others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int), lie: wp.array(dtype=wp.vec3), surface: wp.array2d(dtype=wp.vec4), skin: wp.array2d(dtype=float), F: wp.array2d(dtype=wp.mat33),
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), volume: wp.array2d(dtype=float),
    step: wp.array(dtype=float), particle_volume: float, bond_area: wp.array2d(dtype=float), worn: wp.array2d(dtype=float), opening: float,
    met: wp.array2d(dtype=int),
):
    """How many others each particle overlaps now or will in this substep."""
    b, p = wp.tid()
    if lead[b, p] != b * x.shape[1] + p:
        return
    many = int(0)
    for k in range(count_of[b, p]):
        row = others[b, p, k] // x.shape[1]
        q = others[b, p, k] % x.shape[1]
        apart = x[b, p] - x[row, q] + (lie[b] - lie[row])
        radii = ball(volume[b, p], particle_volume) + ball(volume[row, q], particle_volume)
        if row == b:
            distance = wp.length(apart)
            along = wp.dot(v[b, p] - v[row, q], apart) / wp.max(distance, 1.0e-9)
            if distance + wp.min(step[b] * along, 0.0) < radii:
                many += 1
        elif bonded_still(bond_area[b, p], worn[b, p], bond_area[row, q], worn[row, q], opening):
            continue
        elif overlap_of(apart, v[b, p] - v[row, q], facing(surface[b, p], surface[row, q], F[b, p], F[row, q], apart), radii, skin[b, p] + skin[row, q], step[b]) > 0.0:
            many += 1
    met[b, p] = many


@wp.kernel
def push_apart(
    lead: wp.array2d(dtype=int), copies: wp.array3d(dtype=int), share: wp.array2d(dtype=float), shared: int, others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int), met: wp.array2d(dtype=int), lie: wp.array(dtype=wp.vec3), surface: wp.array2d(dtype=wp.vec4), skin: wp.array2d(dtype=float), F: wp.array2d(dtype=wp.mat33),
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), volume: wp.array2d(dtype=float), density: wp.array2d(dtype=float),
    friction: wp.array(dtype=float), step: wp.array(dtype=float), particle_volume: float, bond_area: wp.array2d(dtype=float), worn: wp.array2d(dtype=float), opening: float, hold: wp.array2d(dtype=float), drawn: wp.array2d(dtype=wp.vec3),
    v_out: wp.array2d(dtype=wp.vec3), drawn_out: wp.array2d(dtype=wp.vec3),
):
    """Velocities after what meets has pushed each other. ``lie`` is where the grid of each row starts in its scene.

    ``drawn`` is how far each particle has slid on other objects while it sticks to them.
    """
    own_row, own_place = wp.tid()
    b = lead[own_row, own_place] // x.shape[1]  # every copy of a particle is pushed as its first
    p = lead[own_row, own_place] % x.shape[1]
    change = wp.vec3(0.0)
    further = wp.vec3(0.0)
    touching = float(0.0)
    for k in range(count_of[b, p]):
        row = others[b, p, k] // x.shape[1]
        q = others[b, p, k] % x.shape[1]
        other = volume[row, q] * (density[row, q] / density[b, p]) * (burden(hold, row, q, step) / burden(hold, b, p, step))
        part = other / (volume[b, p] + other)
        apart = x[b, p] - x[row, q] + (lie[b] - lie[row])
        relative = v[b, p] - v[row, q]
        radii = ball(volume[b, p], particle_volume) + ball(volume[row, q], particle_volume)
        # Each push alone would undo its overlap. Together they must not undo it many times over.
        split = 1.0 / float(wp.max(wp.max(met[b, p], met[row, q]), 1))
        if row == b:
            change += pushed_apart(apart, relative, radii, part, friction[b], step[b]) * split
        elif not bonded_still(bond_area[b, p], worn[b, p], bond_area[row, q], worn[row, q], opening):
            n = facing(surface[b, p], surface[row, q], F[b, p], F[row, q], apart)
            overlap = overlap_of(apart, relative, n, radii, skin[b, p] + skin[row, q], step[b])
            if overlap > 0.0:
                push = overlap / step[b]
                apart_by = split
                if shared != 0:
                    apart_by = split * unlike(copies, share, b, p, row, q)
                sliding = relative - wp.dot(relative, n) * n
                spring = 0.5 * (drawn[b, p] - drawn[row, q])  # each of the two has its own, which is the other way round
                spring = spring - wp.dot(spring, n) * n
                wanted = spring * (HOLD / step[b]) + sliding
                held = wp.min(friction[b] * push / wp.sqrt(wp.dot(wanted, wanted) + 1.0e-12), 1.0)
                change += (push * n - wanted * held) * (part * apart_by)
                # Where it slides, the spring is no longer than the friction holds it.
                further += (spring + step[b] * sliding) * held
                touching += 1.0
    v_out[own_row, own_place] = v[own_row, own_place] + change
    drawn_out[own_row, own_place] = further / wp.max(touching, 1.0)


@wp.func
def spline_of(fx: wp.vec3):
    a = wp.vec3(1.5) - fx
    b = fx - wp.vec3(1.0)
    c = fx - wp.vec3(0.5)
    return wp.matrix_from_rows(0.5 * wp.cw_mul(a, a), wp.vec3(0.75) - wp.cw_mul(b, b), 0.5 * wp.cw_mul(c, c))


@wp.func
def first_node(at: wp.vec3, inv_dx: float):
    return wp.vec3i(int(at[0] * inv_dx - 0.5), int(at[1] * inv_dx - 0.5), int(at[2] * inv_dx - 0.5))


@wp.func
def within(at: wp.vec3i, x_nodes: int, y_nodes: int, z_nodes: int):
    return at[0] >= 0 and at[1] >= 0 and at[2] >= 0 and at[0] < x_nodes and at[1] < y_nodes and at[2] < z_nodes


@wp.kernel
def strength_to_grid(
    bonded: wp.array(dtype=wp.vec2i), area: wp.array2d(dtype=float), strength: wp.array2d(dtype=float), worn: wp.array2d(dtype=float), opening: float,
    at: wp.array2d(dtype=wp.vec3), dx: float, corner: wp.array(dtype=wp.vec3i),
    bears: wp.array4d(dtype=float),
):
    """The force in N that the bonds of an object bear, shared out to its nodes. ``at`` is the place that decides on the nodes."""
    one = bonded[wp.tid()]
    b, p = one[0], one[1]
    place = first_node(at[b, p], 1.0 / dx)
    base = place - corner[b]
    if not within(base, bears.shape[1] - 2, bears.shape[2] - 2, bears.shape[3] - 2):
        return
    if worn[b, p] > GONE * opening:
        return
    w = spline_of(at[b, p] / dx - wp.vec3(float(place[0]), float(place[1]), float(place[2])))
    force = strength[b, p] * area[b, p] * wp.exp(-worn[b, p] / opening)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                wp.atomic_add(bears, b, base[0] + i, base[1] + j, base[2] + k, force * w[i, 0] * w[j, 1] * w[k, 2])


@wp.kernel(enable_backward=False)
def remember_grip(touched: wp.array4d(dtype=wp.vec2), gripped: wp.array4d(dtype=float)):
    """Which nodes a body moves. The solver empties ``touched`` before the bonds need it."""
    b, i, j, k = wp.tid()
    gripped[b, i, j, k] = touched[b, i, j, k][0]


@wp.func
def other_node(node: wp.vec3i, b: int, r: int, lattice: wp.array(dtype=wp.vec3i), corner: wp.array(dtype=wp.vec3i)):
    """The same node of the lattice that all grids share, on the grid of row ``r``."""
    return node + lattice[b] + corner[b] - lattice[r] - corner[r]


# The next three go over every node and every friend of its row, one thread each. ``hold`` is that of the whole object there. Loops over the friends within a thread
# would be shorter, but Warp takes their gradient wrongly.


@wp.kernel
def meet_nodes(
    mass: wp.array4d(dtype=float), heaviest: wp.array(dtype=float), gripped: wp.array4d(dtype=float), friends: wp.array2d(dtype=int),
    lattice: wp.array(dtype=wp.vec3i), corner: wp.array(dtype=wp.vec3i), hold: wp.array2d(dtype=float), step: wp.array(dtype=float),
    every: wp.array4d(dtype=float), fixed: wp.array4d(dtype=float),
):
    """Mass of all bonded objects at each node, and how many of the others a body moves there."""
    pair, i, j, k = wp.tid()
    b = pair // friends.shape[1]
    f = pair % friends.shape[1]
    if f == 0:
        wp.atomic_add(every, b, i, j, k, mass[b, i, j, k] * burden(hold, b, 0, step))
    r = friends[b, f]
    if r < 0:
        return
    at = other_node(wp.vec3i(i, j, k), b, r, lattice, corner)
    if not within(at, mass.shape[1], mass.shape[2], mass.shape[3]):
        return
    wp.atomic_add(every, b, i, j, k, mass[r, at[0], at[1], at[2]] * burden(hold, r, 0, step))
    if gripped[r, at[0], at[1], at[2]] > 0.0 and mass[r, at[0], at[1], at[2]] > LIGHTEST * heaviest[r]:
        wp.atomic_add(fixed, b, i, j, k, 1.0)


@wp.func
def taking_part(mass: wp.array4d(dtype=float), heaviest: wp.array(dtype=float), b: int, node: wp.vec3i):
    return mass[b, node[0], node[1], node[2]] > LIGHTEST * heaviest[b]


@wp.kernel
def need_of_bonds(
    velocity: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float), heaviest: wp.array(dtype=float), gripped: wp.array4d(dtype=float), friends: wp.array2d(dtype=int),
    lattice: wp.array(dtype=wp.vec3i), corner: wp.array(dtype=wp.vec3i), hold: wp.array2d(dtype=float), step: wp.array(dtype=float), every: wp.array4d(dtype=float), fixed: wp.array4d(dtype=float),
    particle_volume: float, bears: wp.array4d(dtype=float),
    need: wp.array4d(dtype=wp.vec4),
):
    """The force in N that would hold bonded objects together at each node, and that which the bonds bear there."""
    pair, i, j, k = wp.tid()
    b = pair // friends.shape[1]
    r = friends[b, pair % friends.shape[1]]
    if r < 0:
        return
    at = other_node(wp.vec3i(i, j, k), b, r, lattice, corner)
    if not within(at, mass.shape[1], mass.shape[2], mass.shape[3]):
        return
    if not (taking_part(mass, heaviest, b, wp.vec3i(i, j, k)) and taking_part(mass, heaviest, r, at)):
        return
    apart = velocity[b, i, j, k] - velocity[r, at[0], at[1], at[2]]
    scale = particle_volume / step[b]
    # What a body moves does not give way, and the other one has to be moved as a whole.
    if gripped[b, i, j, k] > 0.0:
        scale = scale * mass[r, at[0], at[1], at[2]] * burden(hold, r, 0, step)
    elif fixed[b, i, j, k] > 0.0:
        scale = scale * mass[b, i, j, k] * burden(hold, b, 0, step)
    else:
        scale = scale * mass[b, i, j, k] * burden(hold, b, 0, step) * mass[r, at[0], at[1], at[2]] * burden(hold, r, 0, step) / every[b, i, j, k]
    wp.atomic_add(need, b, i, j, k, wp.vec4(apart[0] * scale, apart[1] * scale, apart[2] * scale, 0.5 * (bears[b, i, j, k] + bears[r, at[0], at[1], at[2]])))


@wp.kernel
def hold_to_grid(
    bonded: wp.array(dtype=wp.vec2i), area: wp.array2d(dtype=float), at: wp.array2d(dtype=wp.vec3), dx: float, corner: wp.array(dtype=wp.vec3i), need: wp.array4d(dtype=wp.vec4), worn: wp.array2d(dtype=float), opening: float,
    holds: wp.array4d(dtype=wp.vec2),
):
    """The part of the needed force that the bonds around each particle bear, for its nodes.

    The nodes next to a bond do not carry the same. What counts is the force on all of them together: node by node, the
    one with the most load would let go long before the bond is at its strength.
    """
    one = bonded[wp.tid()]
    b, p = one[0], one[1]
    place = first_node(at[b, p], 1.0 / dx)
    base = place - corner[b]
    if not within(base, need.shape[1] - 2, need.shape[2] - 2, need.shape[3] - 2):
        return
    w = spline_of(at[b, p] / dx - wp.vec3(float(place[0]), float(place[1]), float(place[2])))
    total = wp.vec4(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                total += w[i, 0] * w[j, 1] * w[k, 2] * need[b, base[0] + i, base[1] + j, base[2] + k]
    size = wp.sqrt(total[0] * total[0] + total[1] * total[1] + total[2] * total[2] + 1.0e-20)
    part = float(1.0)
    if worn[b, p] > GONE * opening:
        part = 0.0
    elif size > total[3]:
        part = total[3] / size
    for i in range(3):
        for j in range(3):
            for k in range(3):
                weight = area[b, p] * w[i, 0] * w[j, 1] * w[k, 2]
                wp.atomic_add(holds, b, base[0] + i, base[1] + j, base[2] + k, wp.vec2(weight * part, weight))


@wp.kernel
def join_objects(
    velocity: wp.array4d(dtype=wp.vec3), mass: wp.array4d(dtype=float), heaviest: wp.array(dtype=float), gripped: wp.array4d(dtype=float), friends: wp.array2d(dtype=int),
    lattice: wp.array(dtype=wp.vec3i), corner: wp.array(dtype=wp.vec3i), hold: wp.array2d(dtype=float), step: wp.array(dtype=float), every: wp.array4d(dtype=float), fixed: wp.array4d(dtype=float), holds: wp.array4d(dtype=wp.vec2),
    joined: wp.array4d(dtype=wp.vec3), slip: wp.array4d(dtype=wp.vec3),
):
    """Velocity of the nodes after bonded objects have taken the same one, as far as their bonds bear it, and what remains between them.

    ``friends`` are the rows that each row is bonded to, and ``lattice`` is where its grid starts on the lattice they all
    share. Each pair exchanges its share by the mass of all that meet at the node, so that any number of bonded objects
    ends up with one velocity.
    """
    pair, i, j, k = wp.tid()
    b = pair // friends.shape[1]
    f = pair % friends.shape[1]
    if f == 0:
        wp.atomic_add(joined, b, i, j, k, velocity[b, i, j, k])
    r = friends[b, f]
    if r < 0:
        return
    at = other_node(wp.vec3i(i, j, k), b, r, lattice, corner)
    if not within(at, mass.shape[1], mass.shape[2], mass.shape[3]):
        return
    if not (taking_part(mass, heaviest, b, wp.vec3i(i, j, k)) and taking_part(mass, heaviest, r, at)):
        return
    one = holds[b, i, j, k]
    two = holds[r, at[0], at[1], at[2]]
    if one[1] + two[1] <= 0.0:
        return
    part = (one[0] + two[0]) / (one[1] + two[1])
    apart = velocity[b, i, j, k] - velocity[r, at[0], at[1], at[2]]
    wp.atomic_add(slip, b, i, j, k, apart * (1.0 - part))
    if gripped[b, i, j, k] > 0.0:
        return
    if fixed[b, i, j, k] > 0.0:
        if gripped[r, at[0], at[1], at[2]] > 0.0:
            wp.atomic_add(joined, b, i, j, k, apart * (-part / fixed[b, i, j, k]))
        return
    wp.atomic_add(joined, b, i, j, k, apart * (-part * mass[r, at[0], at[1], at[2]] * burden(hold, r, 0, step) / every[b, i, j, k]))


@wp.kernel
def wear_bonds(
    at: wp.array2d(dtype=wp.vec3), slip: wp.array4d(dtype=wp.vec3), surface: wp.array2d(dtype=wp.vec4), F: wp.array2d(dtype=wp.mat33), bond_area: wp.array2d(dtype=float),
    worn: wp.array2d(dtype=float), step: wp.array(dtype=float), dx: float, corner: wp.array(dtype=wp.vec3i),
    worn_out: wp.array2d(dtype=float),
):
    """How far each bond has opened for good. What is pressed together does not count."""
    b, p = wp.tid()
    if bond_area[b, p] == 0.0:
        worn_out[b, p] = worn[b, p]
        return
    place = first_node(at[b, p], 1.0 / dx)
    base = place - corner[b]
    away = wp.vec3(0.0)
    if within(base, slip.shape[1] - 2, slip.shape[2] - 2, slip.shape[3] - 2):
        w = spline_of(at[b, p] / dx - wp.vec3(float(place[0]), float(place[1]), float(place[2])))
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    away += w[i, 0] * w[j, 1] * w[k, 2] * slip[b, base[0] + i, base[1] + j, base[2] + k]
    if surface[b, p][3] > SURFACE:
        n = faces(surface[b, p], F[b, p])
        away = away - n * wp.max(wp.dot(away, n), 0.0)
    worn_out[b, p] = worn[b, p] + step[b] * wp.sqrt(wp.dot(away, away) + 1.0e-16)


def bonded_pairs(x: torch.Tensor, there: torch.Tensor, scene_of: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
    """Up to ``PARTNERS`` particles of other objects that each particle (R, N) lies on, by their number in the batch; -1 for none.

    Two particles are bonded if each is among the nearest of the other and no farther than one and a half times their
    ``width`` (R, N). Bonds thus always have two ends.
    """
    rows, count = there.shape
    partner = torch.full((rows, count, PARTNERS), -1, dtype=torch.long, device=x.device)
    number = torch.arange(rows * count, device=x.device).view(rows, count)
    for scene in scene_of.unique().tolist():
        own = (scene_of == scene).nonzero()[:, 0]
        if len(own) < 2:
            continue
        mask = there[own]
        names, at, wide, row = number[own][mask], x[own][mask], width[own][mask], own[:, None].expand(-1, count)[mask]
        if len(names) <= PARTNERS:
            continue
        for part in torch.arange(len(names), device=x.device).split(1024):
            apart = torch.cdist(at[part], at, compute_mode="donot_use_mm_for_euclid_dist").masked_fill(row[part][:, None] == row, torch.inf)
            distance, which = apart.topk(PARTNERS, largest=False)
            close = distance < 0.75 * (wide[part][:, None] + wide[which])
            partner.view(-1, PARTNERS)[names[part]] = torch.where(close, names[which], -1)
    mutual = (partner.view(-1, PARTNERS)[partner.clamp_min(0)] == number[..., None, None]).any(-1)
    return partner.masked_fill(~mutual, -1)


@wp.kernel
def let_go(drawn: wp.array2d(dtype=wp.vec3)):
    b, p = wp.tid()
    drawn[b, p] = wp.vec3(0.0)


@dataclass
class Still:
    """Points of the surroundings that never move, as of a table: B scenes, M points. One layer is enough with ``normal``."""

    position: torch.Tensor  # (B, M, 3)
    there: torch.Tensor  # (B, M), which of them exist
    width_m: float  # distance from one to the next
    normal: torch.Tensor | None = None  # (B, M, 3), which way the surface faces; otherwise found from how two or more layers lie


def cells(points: torch.Tensor, there: torch.Tensor, width: float):
    """Order of ``points`` (M, 3) by their cells, ``width`` wide, and where each cell starts. What is not ``there`` comes last.
    Not Warp's own HashGrid: in version 1.8.1 a run after one that built it fails with an illegal memory access."""
    x_cell, y_cell, z_cell = (points / width).floor().long().remainder(CELLS).unbind(1)
    cell = ((x_cell * CELLS + y_cell) * CELLS + z_cell).masked_fill(~there, CELLS**3)
    return cell.argsort(), torch.cat((cell.new_zeros(1), torch.bincount(cell, minlength=CELLS**3 + 1).cumsum(0)))


@wp.kernel(enable_backward=False)
def find_still(
    starts: wp.array(dtype=int), sorted_ids: wp.array(dtype=int), width: float, still: wp.array(dtype=wp.vec3), many: int, points: wp.array(dtype=wp.vec3), scene_of: wp.array(dtype=int),
    stands: wp.array2d(dtype=int), v: wp.array2d(dtype=wp.vec3), ahead: float, reach: float,
    others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int), most: wp.array(dtype=int), nearest: wp.array2d(dtype=float),
):
    """List for each particle the still points within ``reach`` or the way it goes in the time ``ahead``, and how near the nearest is."""
    b, p = wp.tid()
    count_of[b, p] = 0
    nearest[b, p] = NO_ONE
    if stands[b, p] == 0:
        return
    at = points[b * stands.shape[1] + p]
    found = int(0)
    close = float(NO_ONE)
    far = wp.min(reach + wp.length(v[b, p]) * ahead, FARTHEST_M)
    for near_cell in range(27):
        cell = cell_of(at / width + wp.vec3(float(near_cell // 9 - 1), float(near_cell // 3 % 3 - 1), float(near_cell % 3 - 1)))
        for place in range(starts[cell], starts[cell + 1]):
            other = sorted_ids[place]
            distance = wp.length(still[other] - at)
            if distance < far and other // many == scene_of[b]:
                close = wp.min(close, distance)
                if found < others.shape[2]:
                    others[b, p, found] = other
                found += 1
    nearest[b, p] = close
    count_of[b, p] = wp.min(found, others.shape[2])
    if found > 0:
        wp.atomic_max(most, 0, found)


@wp.kernel(enable_backward=False)
def count_still(
    lead: wp.array2d(dtype=int), others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int), lie: wp.array(dtype=wp.vec3), surface: wp.array2d(dtype=wp.vec4), skin: wp.array2d(dtype=float), F: wp.array2d(dtype=wp.mat33),
    still: wp.array(dtype=wp.vec3), still_surface: wp.array(dtype=wp.vec4), still_skin: wp.array(dtype=float), width: float,
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), volume: wp.array2d(dtype=float), step: wp.array(dtype=float), particle_volume: float,
    met: wp.array2d(dtype=int),
):
    b, p = wp.tid()
    if lead[b, p] != b * x.shape[1] + p:
        return
    many = int(0)
    turn = wp.identity(n=3, dtype=float)
    for k in range(count_of[b, p]):
        q = others[b, p, k]
        apart = x[b, p] + lie[b] - still[q]
        n = facing(surface[b, p], still_surface[q], F[b, p], turn, apart)
        if overlap_of(apart, v[b, p], n, ball(volume[b, p], particle_volume) + 0.5 * width, skin[b, p] + still_skin[q], step[b]) > 0.0:
            many += 1
    met[b, p] = many


@wp.kernel
def push_off_still(
    lead: wp.array2d(dtype=int), others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int), lie: wp.array(dtype=wp.vec3), surface: wp.array2d(dtype=wp.vec4), skin: wp.array2d(dtype=float), F: wp.array2d(dtype=wp.mat33),
    still: wp.array(dtype=wp.vec3), still_surface: wp.array(dtype=wp.vec4), still_skin: wp.array(dtype=float), width: float,
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), volume: wp.array2d(dtype=float), step: wp.array(dtype=float), particle_volume: float,
    met: wp.array2d(dtype=int), friction: wp.array(dtype=float), rubbed: wp.array2d(dtype=wp.vec3),
    v_out: wp.array2d(dtype=wp.vec3), rubbed_out: wp.array2d(dtype=wp.vec3),
):
    """``push_apart`` from points that never move. ``rubbed`` is how far each particle has slid on them while it sticks."""
    own_row, own_place = wp.tid()
    b = lead[own_row, own_place] // x.shape[1]
    p = lead[own_row, own_place] % x.shape[1]
    change = wp.vec3(0.0)
    further = wp.vec3(0.0)
    touching = float(0.0)
    turn = wp.identity(n=3, dtype=float)
    for k in range(count_of[b, p]):
        q = others[b, p, k]
        apart = x[b, p] + lie[b] - still[q]
        n = facing(surface[b, p], still_surface[q], F[b, p], turn, apart)
        overlap = overlap_of(apart, v[b, p], n, ball(volume[b, p], particle_volume) + 0.5 * width, skin[b, p] + still_skin[q], step[b])
        if overlap > 0.0:
            push = overlap / step[b]
            sliding = v[b, p] - wp.dot(v[b, p], n) * n
            spring = rubbed[b, p] - wp.dot(rubbed[b, p], n) * n
            wanted = spring * (HOLD / step[b]) + sliding
            held = wp.min(friction[b] * push / wp.sqrt(wp.dot(wanted, wanted) + 1.0e-12), 1.0)
            change += (push * n - wanted * held) / float(wp.max(met[b, p], 1))
            further += (spring + step[b] * sliding) * held
            touching += 1.0
    v_out[own_row, own_place] = v[own_row, own_place] + change
    rubbed_out[own_row, own_place] = further / wp.max(touching, 1.0)


class Meeting:
    """What a rollout needs to know of the particles that may touch each other soon."""

    variant = None  # room in the lists of particles that may meet now; None while no two are near each other
    others = None
    bonds = None
    still = None
    still_room = None  # as ``variant``, for the still points
    still_spare = 0.0
    shared = False  # whether particles belong to several objects
    held = False  # whether any object is held in place
    several = False  # whether scenes have objects of their own rows
    spare = 0.0  # metres by which two particles may come closer before the lists are made anew

    def prepare_meeting(self, x0: torch.Tensor, scene_of: torch.Tensor | None, start: torch.Tensor, copies: torch.Tensor | None, still: Still | None = None):
        """``scene_of`` (B,) is the scene of each row where its objects are rows of their own. ``start`` is the deformation
        that the rollout begins with. ``copies`` (B, N, COPIES) are those of the particle that each one is a copy of, the first
        one first, by their number in the batch, and -1 for none."""
        c, volume = self.config, wp.to_torch(self.volume)
        self.several = scene_of is not None
        within = c.total_lagrangian and c.self_contact  # parts of one object too; the moving grid sees to those by itself
        self.meets = within or scene_of is not None
        if not self.meets:
            return
        self.neighbours = NEIGHBOURS * c.dx if within else NO_ONE
        rows = torch.arange(self.batch, device=x0.device)
        self.scene_index = rows if scene_of is None else scene_of.to(x0.device).long()
        first = torch.full((self.batch,), self.batch, device=x0.device).scatter_reduce(0, self.scene_index, rows, "amin")[self.scene_index]
        lie = self.origin - self.origin[first]
        number = torch.arange(self.batch * self.count, device=x0.device).view(self.batch, self.count)
        first_copy = number if copies is None else copies[..., 0]
        self.lead = wp.from_torch(first_copy.int().contiguous(), dtype=wp.int32)
        self.copies = wp.from_torch((torch.stack((number, *[torch.full_like(number, -1)] * (COPIES - 1)), -1) if copies is None else copies).int().contiguous(), dtype=wp.int32)
        self.shared = copies is not None
        self.there = self.active_mask & (volume > 0) & (first_copy == number)
        stands = wp.from_torch((self.active_mask & (first_copy == number)).int().contiguous(), dtype=wp.int32)
        self.stands = stands  # active, and not the further copy of another
        self.widest = (1.2 if scene_of is None else 1.5) * float((volume * self.there).max() * c.particle_volume_m3) ** (1 / 3)
        self.others = wp.zeros((self.batch, self.count, LISTED), dtype=wp.int32, device=self.device)
        self.count_of = wp.zeros((self.batch, self.count), dtype=wp.int32, device=self.device)
        self.met = wp.zeros((self.batch, self.count), dtype=wp.int32, device=self.device)
        self.most = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.lie = wp.from_torch(lie.contiguous().float(), dtype=wp.vec3)
        self.first_at = wp.from_torch((x0 - self.origin[:, None] + lie[:, None]).contiguous().float(), dtype=wp.vec3)
        self.scene_of = wp.from_torch(self.scene_index.int().contiguous(), dtype=wp.int32)
        # Scenes lie far from each other.
        self.shift = lie[:, None] + 100.0 * self.scene_index[:, None, None] * torch.tensor([1.0, 0.0, 0.0], device=x0.device)
        surface, skin = (wp.zeros((self.batch, self.count), dtype=kind, device=self.device) for kind in (wp.vec4, wp.float32))
        if scene_of is not None:
            width = AROUND * self.widest / 1.5
            starts, order, points = self.table(x0 - self.origin[:, None], width)
            wp.launch(find_surface, dim=(self.batch, self.writers), device=self.device, record_tape=False, inputs=[
                starts, order, width, points, stands, self.volume, c.particle_volume_m3, self.scene_of], outputs=[surface, skin])
            # How far each particle reaches towards other objects: half its width, but objects that lie closer than that in the
            # first frame, as their surfaces are only known so well, are not thrown apart.
            wide = 0.5 * (volume * c.particle_volume_m3).pow(1 / 3)
            skin = wp.from_torch(wide.minimum(0.5 * wp.to_torch(skin)).contiguous(), dtype=wp.float32)
            normal = wp.to_torch(surface)
            normal[..., :3] = (start.mT @ normal[..., :3, None])[..., 0]  # before that deformation
        self.pairs = self.lie, surface, skin
        self.still = None
        if still is not None:
            self.prepare_still(still, first, surface)
        self.nothing = wp.zeros((self.batch, self.count), dtype=wp.vec3, device=self.device)
        self.no_bond = wp.zeros((self.batch, self.count), dtype=wp.float32, device=self.device)

    def prepare_bonds(self, partner: torch.Tensor):
        """``partner`` (B, N, PARTNERS) as from ``bonded_pairs``."""
        # Beside the edge of a smaller object there are still particles near it, but none opposite.
        flat = lambda value: value.flatten(0, 1)[partner.clamp_min(0)]
        surface, at = wp.to_torch(self.pairs[1]), wp.to_torch(self.first_at)
        outward = lambda one: one[..., :3] * ((one[..., 3:] > SURFACE) * (SURFACE / one[..., 3:].clamp_min(SURFACE)) ** FLATTER)
        normal = torch.nn.functional.normalize(outward(flat(surface)) - outward(surface)[:, :, None], dim=-1)
        apart, width = at[:, :, None] - flat(at), (wp.to_torch(self.volume) * self.config.particle_volume_m3).pow(1 / 3)
        beside = (apart - (apart * normal).sum(-1, keepdim=True) * normal).norm(dim=-1)
        clear = normal.norm(dim=-1) > 0.5  # a sheet of one layer has no surface
        partner = partner.masked_fill(clear & (beside >= BESIDE * 0.5 * (width[..., None] + flat(width))), -1)
        stuck = (partner >= 0).any(-1)
        area = (wp.to_torch(self.volume) * self.config.particle_volume_m3).pow(2 / 3) * stuck
        row, place, _ = (partner >= 0).nonzero(as_tuple=True)
        pairs = torch.stack((row, partner[partner >= 0] // self.count), 1)
        pairs = torch.cat((pairs, pairs.flip(1))).unique(dim=0)
        many = pairs[:, 0].bincount(minlength=self.batch)
        friends = torch.full((self.batch, max(int(many.max()), 1)), -1, dtype=torch.int32, device=partner.device)
        friends[pairs[:, 0], torch.arange(len(pairs), device=partner.device) - (many.cumsum(0) - many)[pairs[:, 0]]] = pairs[:, 1].int()
        lattice = (self.origin / self.config.dx).round().int()
        bonded = stuck.nonzero().int() if stuck.any() else torch.zeros(1, 2, dtype=torch.int32, device=partner.device)
        self.bonds = (wp.from_torch(bonded.contiguous(), dtype=wp.vec2i), wp.from_torch(area.float().contiguous(), dtype=wp.float32),
                      wp.from_torch(friends.contiguous(), dtype=wp.int32), wp.from_torch(lattice.contiguous(), dtype=wp.vec3i))

    def stay(self, before, flying, kept, hold, step):
        """The velocities ``flying`` after what holds objects in place, in ``kept`` if anything does."""
        if not self.held:
            return flying
        wp.launch(hold_in_place, dim=(self.batch, self.count), device=self.device, inputs=[before.x, flying, self.lie, self.first_at, hold, step], outputs=[kept])
        return kept

    def combine(self, gathered, after, share):
        """The velocities and their slopes of particles whose copies have ``gathered`` them from several grids."""
        wp.launch(combine_copies, dim=(self.batch, self.count), device=self.device, inputs=[self.copies, share, *gathered], outputs=[after.v, after.C])

    def grip(self, touched, room):
        if self.bonds is not None:
            wp.launch(remember_grip, dim=touched.shape, device=self.device, record_tape=False, inputs=[touched], outputs=[room[0]])

    def join(self, before, after, at, velocity, mass, room, strength, hold, step, tape=None):
        """The velocity of the nodes after the bonds between objects. ``at`` (B, N) decides which nodes a particle has."""
        if self.bonds is None:
            return velocity
        c, (bonded, area, friends, lattice), (gripped, bears, every, fixed, need, holds, joined, slip) = self.config, self.bonds, room
        if tape is None:
            for sums in room[1:]:
                sums.zero_()
        nodes = self.batch * friends.shape[1], *velocity.shape[1:]
        where = [self.heaviest, gripped, friends, lattice, self.corner, hold, step]
        wp.launch(strength_to_grid, dim=len(bonded), device=self.device, inputs=[bonded, area, strength, before.worn, c.bond_opening_m, at, c.dx, self.corner], outputs=[bears])
        wp.launch(meet_nodes, dim=nodes, device=self.device, inputs=[mass, *where], outputs=[every, fixed])
        wp.launch(need_of_bonds, dim=nodes, device=self.device, inputs=[velocity, mass, *where, every, fixed, c.particle_volume_m3, bears], outputs=[need])
        wp.launch(hold_to_grid, dim=len(bonded), device=self.device, inputs=[bonded, area, at, c.dx, self.corner, need, constant(before.worn), c.bond_opening_m], outputs=[holds])
        wp.launch(join_objects, dim=nodes, device=self.device, inputs=[velocity, mass, *where, every, fixed, holds], outputs=[joined, slip])
        wp.launch(wear_bonds, dim=(self.batch, self.count), device=self.device, inputs=[
            at, slip, self.pairs[1], before.F, area, before.worn, step, c.dx, self.corner], outputs=[after.worn])
        return joined

    def table(self, x, width):
        """Particles at ``x`` in the order of their ``cells``, and where each cell starts."""
        points = (x + self.shift).flatten(0, 1).contiguous()
        self.sorted, starts = cells(points, self.there.flatten(), width)
        return wp.from_torch(starts.int(), dtype=wp.int32), wp.from_torch(self.sorted.int(), dtype=wp.int32), wp.from_torch(points, dtype=wp.vec3)

    def prepare_still(self, still: Still, first: torch.Tensor, surface):
        """Put the ``still`` points in order, once for all, and find out where their surface faces."""
        c, device = self.config, self.device
        scenes, many = still.there.shape
        row_of_scene = torch.zeros(scenes, dtype=torch.long, device=first.device)
        row_of_scene[self.scene_index] = first
        at = still.position.float() - self.origin[row_of_scene][:, None]  # as the particles are with ``lie``
        far = 100.0 * torch.arange(scenes, device=first.device)[:, None, None] * torch.tensor([1.0, 0.0, 0.0], device=first.device)
        flat = lambda value, kind: wp.from_torch(value.flatten(0, 1).contiguous(), dtype=kind)
        there, apart = still.there.flatten(), flat(at + far, wp.vec3)
        width = AROUND * still.width_m
        order, starts = cells(wp.to_torch(apart), there, width)
        normal, nearest = wp.zeros((scenes, many), dtype=wp.vec4, device=device), wp.zeros((scenes, many), dtype=wp.float32, device=device)
        wp.launch(find_surface, dim=(scenes, many), device=device, record_tape=False, inputs=[
            wp.from_torch(starts.int(), dtype=wp.int32), wp.from_torch(order.int(), dtype=wp.int32), width, apart, wp.from_torch(still.there.int().contiguous(), dtype=wp.int32),
            wp.full((scenes, many), 1.0, dtype=wp.float32, device=device), c.particle_volume_m3, wp.from_torch(torch.arange(scenes, device=first.device).int(), dtype=wp.int32)], outputs=[normal, nearest])
        if still.normal is not None:
            facing_out = torch.nn.functional.normalize(still.normal.float(), dim=-1)
            normal = wp.from_torch(torch.cat((facing_out, torch.full_like(facing_out[..., :1], FACE)), -1).contiguous(), dtype=wp.vec4)
        # The cells for looking up what is near do not change any more, so that they have to be as wide as anyone looks.
        order, starts = cells(wp.to_torch(apart), there, FARTHEST_M)
        self.still_table = wp.from_torch(starts.int(), dtype=wp.int32), wp.from_torch(order.int(), dtype=wp.int32), FARTHEST_M, apart, many
        self.still_others = wp.zeros((self.batch, self.count, LISTED), dtype=wp.int32, device=device)
        self.still_count, self.still_met = (wp.zeros((self.batch, self.count), dtype=wp.int32, device=device) for _ in range(2))
        self.near_still = wp.zeros((self.batch, self.count), dtype=wp.float32, device=device)
        self.widest = max(self.widest, 1.5 * 0.5 * (self.widest / 1.5 + still.width_m))
        # As among objects, nobody is thrown off a table that it already lies in. All of that goes to the side of the particle.
        self.still_room = self.look_for_still(wp.to_torch(self.first_at) - wp.to_torch(self.lie)[:, None], None, 0.0, 2 * still.width_m)
        half = 0.5 * still.width_m
        wide = 0.5 * (wp.to_torch(self.volume) * c.particle_volume_m3).pow(1 / 3)
        skin = wide.minimum(wp.to_torch(self.near_still) - half)
        self.still = (self.lie, surface, wp.from_torch(skin.contiguous(), dtype=wp.float32)), (
            flat(at, wp.vec3), flat(wp.to_torch(normal), wp.vec4), wp.full(scenes * many, half, dtype=wp.float32, device=device), still.width_m)

    def look_for_still(self, x, v, ahead, reach) -> int | None:
        """List the still points near the particles at ``x``. Returns the room in the lists, None if nothing is near."""
        points, v = wp.from_torch((x + self.shift).flatten(0, 1).contiguous(), dtype=wp.vec3), wp.from_torch((torch.zeros_like(x) if v is None else v).contiguous(), dtype=wp.vec3)
        while True:
            self.most.zero_()
            wp.launch(find_still, dim=(self.batch, self.writers), device=self.device, record_tape=False, inputs=[
                *self.still_table, points, self.scene_of, self.stands, v, ahead, reach], outputs=[self.still_others, self.still_count, self.most, self.near_still])
            most, room = int(self.most.numpy()[0]), self.still_others.shape[2]
            if most <= room:
                return room if most else None
            self.still_others = wp.zeros((self.batch, self.count, 2 * most), dtype=wp.int32, device=self.device)

    def mean_of_scene(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean (B, 3) of ``values`` (B, N, 3) over the particles of the scene that each row belongs to."""
        add = lambda rows: rows.new_zeros(rows.shape).index_add(0, self.scene_index, rows)[self.scene_index]
        return add((values * mask).sum(1)) / add(mask.sum(1).to(values.dtype)).clamp_min(1)

    def meet(self, x, v, step):
        """List the particles that may touch each other in the next substeps, for ``push_apart``.

        A pair is listed if it could meet at one and a half times the speed at which it moves now. Most pairs near
        each other move together, so the lists stay short, while the search itself has to look much farther.
        """
        if not self.meets:
            return
        mask = self.there[..., None]
        drift = self.mean_of_scene(v, mask)
        fastest = float(((v - drift[:, None]) * mask).norm(dim=-1).max())
        ahead = 1.5 * MEET_SUBSTEPS * float(wp.to_torch(step).max())
        if self.still is not None:
            self.meet_still(x, v, ahead)
        # The lists hold while no two particles can have come closer by the room they were made with. Fast scenes would
        # need too much room, and are searched every time, for the pairs that are quick enough to meet.
        closer = 2 * fastest * ahead
        if self.spare:
            gone = (x - self.listed_at) * mask
            gone = gone - self.mean_of_scene(gone, mask)[:, None]
            if closer + 2 * float((gone * mask).norm(dim=-1).max()) <= self.spare:
                return
        room = max(2 * closer, SPARE_M)
        self.spare = room if self.widest + room <= FARTHEST_M else 0.0
        self.listed_at = x.clone()
        reach = self.widest + self.spare if self.spare else min(self.widest + closer, FARTHEST_M) if math.isfinite(fastest) else FARTHEST_M
        starts, order, points = self.table(x, reach)
        table = starts, order, reach, points, wp.from_torch(wp.to_torch(points)[self.sorted].contiguous(), dtype=wp.vec3)
        while True:
            self.most.zero_()
            wp.launch(find_meeting, dim=(self.batch, self.writers), device=self.device, record_tape=False, inputs=[
                *table, wp.from_torch(v.contiguous(), dtype=wp.vec3), wp.from_torch(drift.contiguous(), dtype=wp.vec3), self.first_at,
                self.volume, self.stands, self.widest, fastest, ahead, self.spare, self.neighbours, self.scene_of], outputs=[self.others, self.count_of, self.most])
            most, room = int(self.most.numpy()[0]), self.others.shape[2]
            if most <= room:
                break
            self.others = wp.zeros((self.batch, self.count, 2 * most), dtype=wp.int32, device=self.device)
        self.variant = room if most else None

    def meet_still(self, x, v, ahead):
        """``meet`` for the still points: the lists hold as long as nobody has gone farther than the room they were made
        with. Where some are too fast for that, each looks as far as it goes itself, every time."""
        mask = self.there[..., None]
        further = float((v * mask).norm(dim=-1).max()) * ahead
        if self.still_spare and further + float(((x - self.still_listed_at) * mask).norm(dim=-1).max()) <= self.still_spare:
            return
        slow = math.isfinite(further) and 2 * further <= SPARE_M
        self.still_spare, self.still_listed_at = SPARE_M if slow else 0.0, x.clone()
        self.still_room = self.look_for_still(x, v, 0.0 if slow else ahead, self.widest + self.still_spare)

    def push_off(self, before, after, flying, pushed, step, tape=None):
        """The velocities ``flying`` after the still points have pushed back, in ``pushed`` unless none is near."""
        if self.still is None:
            return flying
        if self.still_room is None:
            wp.launch(let_go, dim=(self.batch, self.count), device=self.device, outputs=[after.rubbed])
            return flying
        (lie, surface, skin), around, volume = *self.still, self.config.particle_volume_m3
        values = [self.lead, self.still_others, self.still_count, lie, surface, skin, before.F, *around, before.x, flying, self.volume, step, volume]
        count = lambda: wp.launch(count_still, dim=(self.batch, self.writers), device=self.device, record_tape=False, inputs=values, outputs=[self.still_met])
        count()
        wp.launch(push_off_still, dim=(self.batch, self.writers), device=self.device, inputs=[
            *values, self.still_met, self.plane_friction, constant(before.rubbed)], outputs=[pushed, after.rubbed])
        if tape is not None:
            tape.record_func(count, [before.x, flying, pushed])
        return pushed

    def push(self, before, after, pushed, density, hold, share, step, tape=None):
        """The velocities of ``before`` after what meets has pushed each other, in ``pushed`` unless nothing is near."""
        if self.variant is None:
            if self.several:
                wp.launch(let_go, dim=(self.batch, self.count), device=self.device, outputs=[after.drawn])
            return before.v
        # What friction remembers passes no gradient back. Particles at rest tremble by some 1e-8 m, and the slope of that
        # grows by half in every substep, although nothing of it can be seen in the motion.
        drawn = (constant(before.drawn), after.drawn) if self.several else (self.nothing, self.nothing)
        bond = [self.no_bond, self.no_bond] if self.bonds is None else [self.bonds[1], constant(before.worn)]
        bond.append(self.config.bond_opening_m)
        pairs, volume = [*self.pairs, before.F], self.config.particle_volume_m3
        count = lambda: wp.launch(count_meeting, dim=(self.batch, self.writers), device=self.device, record_tape=False, inputs=[
            self.lead, self.others, self.count_of, *pairs, before.x, before.v, self.volume, step, volume, *bond], outputs=[self.met])
        count()
        wp.launch(push_apart, dim=(self.batch, self.writers), device=self.device, inputs=[
            self.lead, self.copies, share, int(self.shared), self.others, self.count_of, self.met, *pairs, before.x, before.v, self.volume, density, self.plane_friction, step, volume, *bond, hold, drawn[0]], outputs=[pushed, drawn[1]])
        if tape is not None:
            tape.record_func(count, [before.x, before.v, pushed])  # on the way back, the counts of this substep are needed again
        return pushed
