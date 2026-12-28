"""Sums over the neighbours of many points, one GPU thread for each point.

Scenes never mix. Points are (N, 4) with the scene times ``SCENE_GAP_M`` in the last column, as in ``particle_fill``.
"""

from __future__ import annotations

import torch
import warp as wp

APART_M = 8.0  # scenes stand this far apart in the search grid, which only proposes neighbours

Mat32 = wp.types.matrix(shape=(3, 2), dtype=wp.float32)


@wp.kernel(enable_backward=False)
def spreads(grid: wp.uint64, search: wp.array(dtype=wp.vec3), place: wp.array(dtype=wp.vec3), scene: wp.array(dtype=int),
            other: wp.array(dtype=wp.vec3), other_scene: wp.array(dtype=int), value: wp.array(dtype=wp.vec3), reach: float,
            count: wp.array(dtype=float), moment: wp.array(dtype=wp.mat33)):
    """Number of neighbours within ``reach`` and the second moment of their ``value`` about its mean."""
    i = wp.tid()
    n = float(0.0)
    first = wp.vec3(0.0)
    second = wp.mat33(0.0)
    for j in wp.hash_grid_query(grid, search[i], 1.02 * reach):
        if other_scene[j] == scene[i] and wp.length(other[j] - place[i]) < reach:
            away = value[j] - place[i]
            n = n + 1.0
            first = first + away
            second = second + wp.outer(away, away)
    count[i] = n
    n = wp.max(n, 1.0)
    first = first / n
    moment[i] = second / n - wp.outer(first, first)


@wp.kernel(enable_backward=False)
def curves(grid: wp.uint64, search: wp.array(dtype=wp.vec3), place: wp.array(dtype=wp.vec3), scene: wp.array(dtype=int),
           other: wp.array(dtype=wp.vec3), other_scene: wp.array(dtype=int), value: wp.array(dtype=wp.vec3), reach: float,
           axes: wp.array(dtype=wp.mat33),
           line: wp.array(dtype=wp.mat33), line_value: wp.array(dtype=Mat32),
           surface: wp.array(dtype=wp.spatial_matrix), surface_value: wp.array(dtype=wp.spatial_vector)):
    """Normal equations of the middle line and the middle surface through the neighbours, along ``axes``."""
    i = wp.tid()
    turn = wp.transpose(axes[i])
    of_line = wp.mat33(0.0)
    at_line = Mat32()
    of_surface = wp.spatial_matrix()
    at_surface = wp.spatial_vector()
    for j in wp.hash_grid_query(grid, search[i], 1.02 * reach):
        if other_scene[j] == scene[i] and wp.length(other[j] - place[i]) < reach:
            at = turn * (value[j] - place[i]) / reach
            t = at[2]
            u = at[1]
            power = wp.vec3(1.0, t, t * t)
            of_line = of_line + wp.outer(power, power)
            for a in range(3):
                at_line[a, 0] = at_line[a, 0] + power[a] * at[0]
                at_line[a, 1] = at_line[a, 1] + power[a] * at[1]
            terms = wp.spatial_vector(1.0, u, t, 0.5 * u * u, u * t, 0.5 * t * t)
            of_surface = of_surface + wp.outer(terms, terms)
            at_surface = at_surface + terms * at[0]
    line[i] = of_line
    line_value[i] = at_line
    surface[i] = of_surface
    surface_value[i] = at_surface


@wp.kernel(enable_backward=False)
def any_near(grid: wp.uint64, search: wp.array(dtype=wp.vec3), place: wp.array(dtype=wp.vec3), scene: wp.array(dtype=int),
             other: wp.array(dtype=wp.vec3), other_scene: wp.array(dtype=int), reach: float, found: wp.array(dtype=int)):
    i = wp.tid()
    for j in wp.hash_grid_query(grid, search[i], 1.02 * reach):
        if other_scene[j] == scene[i] and wp.length(other[j] - place[i]) < reach:
            found[i] = 1
            return


@wp.kernel(enable_backward=False)
def nearest(grid: wp.uint64, search: wp.array(dtype=wp.vec3), place: wp.array(dtype=wp.vec3), scene: wp.array(dtype=int),
            other: wp.array(dtype=wp.vec3), other_scene: wp.array(dtype=int), reach: float,
            distance: wp.array2d(dtype=float), index: wp.array2d(dtype=int)):
    """The nearest neighbours in order, as many as the arrays are wide."""
    i = wp.tid()
    most = distance.shape[1]
    for k in range(most):
        distance[i, k] = 1.0e9
    for j in wp.hash_grid_query(grid, search[i], 1.02 * reach):
        if other_scene[j] == scene[i]:
            away = wp.length(other[j] - place[i])
            if away < reach and away < distance[i, most - 1]:
                k = most - 1
                while k > 0 and distance[i, k - 1] > away:
                    distance[i, k] = distance[i, k - 1]
                    index[i, k] = index[i, k - 1]
                    k = k - 1
                distance[i, k] = away
                index[i, k] = j


class Neighbours:
    """The points ``cloud`` (M, 4), ready to be looked up within ``reach``."""

    def __init__(self, cloud: torch.Tensor, reach: float, gap: float):
        wp.init()
        self.device, self.reach, self.gap = str(cloud.device), reach, gap
        self.low = cloud[:, :3].amin(0)
        self.other, self.scene = self._split(cloud)
        self.search = self._apart(cloud)
        self.grid = wp.HashGrid(128, 128, 128, device=self.device)
        self.grid.build(self.search, reach)

    def _split(self, points):
        return wp.from_torch(points[:, :3].float().contiguous(), dtype=wp.vec3), wp.from_torch((points[:, 3] / self.gap).round().int().contiguous(), dtype=wp.int32)

    def _apart(self, points):
        shift = (points[:, 3:] / self.gap).round() * APART_M * torch.tensor([1.0, 0.0, 0.0], device=points.device)
        return wp.from_torch((points[:, :3] - self.low + shift).float().contiguous(), dtype=wp.vec3)

    def _inputs(self, points, value=None):
        place, scene = self._split(points)
        inputs = [self.grid.id, self._apart(points), place, scene, self.other, self.scene]
        if value is not None:
            inputs.append(wp.from_torch(value[:, :3].float().contiguous(), dtype=wp.vec3))
        return [*inputs, self.reach]

    def _run(self, kernel, points, inputs, *kinds):
        out = [wp.zeros(len(points), dtype=kind, device=self.device) for kind in kinds]
        wp.launch(kernel, len(points), inputs=inputs, outputs=out, device=self.device, record_tape=False)
        return [wp.to_torch(values) for values in out]

    def spread(self, points, value):
        """Count (N,) and second moments (N, 3, 3) of the ``value`` (M, 3) of the neighbours of ``points``."""
        return self._run(spreads, points, self._inputs(points, value), wp.float32, wp.mat33)

    def curve(self, points, value, axes):
        """Matrix and right side of the line (N, 3, 3), (N, 3, 2) and of the surface (N, 6, 6), (N, 6)."""
        inputs = [*self._inputs(points, value), wp.from_torch(axes.float().contiguous(), dtype=wp.mat33)]
        return self._run(curves, points, inputs, wp.mat33, Mat32, wp.spatial_matrix, wp.spatial_vector)

    def near(self, points):
        """Whether each point has a neighbour."""
        return self._run(any_near, points, self._inputs(points), wp.int32)[0] > 0

    def nearest(self, points, most: int):
        """Distances and indices (N, most) of the nearest ones within reach, 1e9 where there are fewer."""
        shape = len(points), most
        distance, index = wp.zeros(shape, dtype=wp.float32, device=self.device), wp.zeros(shape, dtype=wp.int32, device=self.device)
        wp.launch(nearest, len(points), inputs=self._inputs(points), outputs=[distance, index], device=self.device, record_tape=False)
        return wp.to_torch(distance), wp.to_torch(index).long()
