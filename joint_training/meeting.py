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
"""

from __future__ import annotations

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
BESIDE = 0.8  # widths by which two particles may lie beside each other and still be opposite; half a diagonal is 0.71
HOLD = 0.25  # stiffness of the friction spring between objects, over the most that one substep can take
NO_ONE = 1.0e9  # a distance at which no neighbours are left within one object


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
    if two[3] > SURFACE:
        m = faces(two, F_two)
        if wp.dot(m, apart) > 0.0:
            n += m * wp.pow(SURFACE / two[3], FLATTER)
    if one[3] > SURFACE:
        m = faces(one, F_one)
        if wp.dot(m, apart) < 0.0:
            n -= m * wp.pow(SURFACE / one[3], FLATTER)
    size = wp.length(n)
    if size > 1.0e-12:
        return n / size
    return apart / wp.max(wp.length(apart), 1.0e-9)


@wp.func
def overlap_of(apart: wp.vec3, relative: wp.vec3, n: wp.vec3, widths: float, skins: float, step: float):
    """How far two particles of different objects are into each other along ``n`` after this step; 0 if they are not opposite."""
    along = wp.dot(apart, n)
    if wp.length(apart - along * n) >= BESIDE * widths:
        return 0.0
    return wp.max(skins - (along + wp.min(step * wp.dot(relative, n), 0.0)), 0.0)


@wp.kernel(enable_backward=False)
def count_meeting(
    others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int), lie: wp.array(dtype=wp.vec3), surface: wp.array2d(dtype=wp.vec4), skin: wp.array2d(dtype=float), F: wp.array2d(dtype=wp.mat33),
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), volume: wp.array2d(dtype=float),
    step: wp.array(dtype=float), particle_volume: float,
    met: wp.array2d(dtype=int),
):
    """How many others each particle overlaps now or will in this substep."""
    b, p = wp.tid()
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
        elif overlap_of(apart, v[b, p] - v[row, q], facing(surface[b, p], surface[row, q], F[b, p], F[row, q], apart), radii, skin[b, p] + skin[row, q], step[b]) > 0.0:
            many += 1
    met[b, p] = many


@wp.kernel
def push_apart(
    others: wp.array3d(dtype=int), count_of: wp.array2d(dtype=int), met: wp.array2d(dtype=int), lie: wp.array(dtype=wp.vec3), surface: wp.array2d(dtype=wp.vec4), skin: wp.array2d(dtype=float), F: wp.array2d(dtype=wp.mat33),
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), volume: wp.array2d(dtype=float), density: wp.array2d(dtype=float),
    friction: wp.array(dtype=float), step: wp.array(dtype=float), particle_volume: float, drawn: wp.array2d(dtype=wp.vec3),
    v_out: wp.array2d(dtype=wp.vec3), drawn_out: wp.array2d(dtype=wp.vec3),
):
    """Velocities after what meets has pushed each other. ``lie`` is where the grid of each row starts in its scene.

    ``drawn`` is how far each particle has slid on other objects while it sticks to them.
    """
    b, p = wp.tid()
    change = wp.vec3(0.0)
    further = wp.vec3(0.0)
    touching = float(0.0)
    for k in range(count_of[b, p]):
        row = others[b, p, k] // x.shape[1]
        q = others[b, p, k] % x.shape[1]
        other = volume[row, q] * (density[row, q] / density[b, p])
        part = other / (volume[b, p] + other)
        apart = x[b, p] - x[row, q] + (lie[b] - lie[row])
        relative = v[b, p] - v[row, q]
        radii = ball(volume[b, p], particle_volume) + ball(volume[row, q], particle_volume)
        # Each push alone would undo its overlap. Together they must not undo it many times over.
        shared = 1.0 / float(wp.max(wp.max(met[b, p], met[row, q]), 1))
        if row == b:
            change += pushed_apart(apart, relative, radii, part, friction[b], step[b]) * shared
        else:
            n = facing(surface[b, p], surface[row, q], F[b, p], F[row, q], apart)
            overlap = overlap_of(apart, relative, n, radii, skin[b, p] + skin[row, q], step[b])
            if overlap > 0.0:
                push = overlap / step[b]
                sliding = relative - wp.dot(relative, n) * n
                spring = 0.5 * (drawn[b, p] - drawn[row, q])  # each of the two has its own, which is the other way round
                spring = spring - wp.dot(spring, n) * n
                wanted = spring * (HOLD / step[b]) + sliding
                held = wp.min(friction[b] * push / wp.sqrt(wp.dot(wanted, wanted) + 1.0e-12), 1.0)
                change += (push * n - wanted * held) * (part * shared)
                # Where it slides, the spring is no longer than the friction holds it.
                further += (spring + step[b] * sliding) * held
                touching += 1.0
    v_out[b, p] = v[b, p] + change
    drawn_out[b, p] = further / wp.max(touching, 1.0)


@wp.kernel
def let_go(drawn: wp.array2d(dtype=wp.vec3)):
    b, p = wp.tid()
    drawn[b, p] = wp.vec3(0.0)


class Meeting:
    """What a rollout needs to know of the particles that may touch each other soon."""

    variant = None  # room in the lists of particles that may meet now; None while no two are near each other
    others = None
    several = False  # whether scenes have objects of their own rows
    spare = 0.0  # metres by which two particles may come closer before the lists are made anew

    def prepare_meeting(self, x0: torch.Tensor, scene_of: torch.Tensor | None, start: torch.Tensor):
        """``scene_of`` (B,) is the scene of each row where its objects are rows of their own. ``start`` is the deformation
        that the rollout begins with."""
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
        self.there = self.active_mask & (volume > 0)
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
                starts, order, width, points, self.active, self.volume, c.particle_volume_m3, self.scene_of], outputs=[surface, skin])
            # How far each particle reaches towards other objects: half its width, but objects that lie closer than that in the
            # first frame, as their surfaces are only known so well, are not thrown apart.
            wide = 0.5 * (volume * c.particle_volume_m3).pow(1 / 3)
            skin = wp.from_torch(wide.minimum(0.5 * wp.to_torch(skin)).contiguous(), dtype=wp.float32)
            normal = wp.to_torch(surface)
            normal[..., :3] = (start.mT @ normal[..., :3, None])[..., 0]  # before that deformation
        self.pairs = self.lie, surface, skin
        self.nothing = wp.zeros((self.batch, self.count), dtype=wp.vec3, device=self.device)

    def table(self, x, width):
        """Particles at ``x`` in the order of their cells, ``width`` wide, and where each cell starts. Those that cannot touch
        come last. Not Warp's own HashGrid: in version 1.8.1 a run after one that built it fails with an illegal memory access."""
        points = (x + self.shift).flatten(0, 1).contiguous()
        x_cell, y_cell, z_cell = (points / width).floor().long().remainder(CELLS).unbind(1)
        cell = ((x_cell * CELLS + y_cell) * CELLS + z_cell).masked_fill(~self.there.flatten(), CELLS**3)
        self.sorted = cell.argsort()
        starts = torch.cat((cell.new_zeros(1), torch.bincount(cell, minlength=CELLS**3 + 1).cumsum(0)))
        return wp.from_torch(starts.int(), dtype=wp.int32), wp.from_torch(self.sorted.int(), dtype=wp.int32), wp.from_torch(points, dtype=wp.vec3)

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
                self.volume, self.active, self.widest, fastest, ahead, self.spare, self.neighbours, self.scene_of], outputs=[self.others, self.count_of, self.most])
            most, room = int(self.most.numpy()[0]), self.others.shape[2]
            if most <= room:
                break
            self.others = wp.zeros((self.batch, self.count, 2 * most), dtype=wp.int32, device=self.device)
        self.variant = room if most else None

    def push(self, before, after, pushed, density, step, tape=None):
        """The velocities of ``before`` after what meets has pushed each other, in ``pushed`` unless nothing is near."""
        if self.variant is None:
            if self.several:
                wp.launch(let_go, dim=(self.batch, self.count), device=self.device, outputs=[after.drawn])
            return before.v
        drawn = (before.drawn, after.drawn) if self.several else (self.nothing, self.nothing)
        pairs, volume = [*self.pairs, before.F], self.config.particle_volume_m3
        count = lambda: wp.launch(count_meeting, dim=(self.batch, self.writers), device=self.device, record_tape=False, inputs=[
            self.others, self.count_of, *pairs, before.x, before.v, self.volume, step, volume], outputs=[self.met])
        count()
        wp.launch(push_apart, dim=(self.batch, self.writers), device=self.device, inputs=[
            self.others, self.count_of, self.met, *pairs, before.x, before.v, self.volume, density, self.plane_friction, step, volume, drawn[0]], outputs=[pushed, drawn[1]])
        if tape is not None:
            tape.record_func(count, [before.x, before.v, pushed])  # on the way back, the counts of this substep are needed again
        return pushed
