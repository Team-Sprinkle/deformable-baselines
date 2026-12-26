import pytest
import torch

from joint_training.data.scene import face_surfaces, make_scene
from joint_training.particle_fill import _Voxels, fill_particles, relative_volume


def _scene(shift=0.0):
    corners = torch.tensor([
        [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.01, 0.0]],
        [[0.0, 0.0, 0.02], [0.02, 0.0, 0.02], [0.0, 0.01, 0.02]],
    ]) + shift
    return make_scene(torch.ones(1), (0.0, -9.8, 0.0), surfaces=face_surfaces(
        corners.expand(2, 2, 3, 3), torch.ones(2, dtype=torch.bool), torch.tensor([0.005])))


def _batch(*scenes):
    return {key: torch.stack([scene[key] for scene in scenes]) for key in scenes[0]}


def test_hidden_grip_material_and_sparse_sheets_are_filled() -> None:
    sheet = torch.cartesian_prod(torch.arange(12) * 0.005 + 0.02, torch.tensor([0.005]), torch.arange(8) * 0.005 - 0.01)
    extra, mask = fill_particles(sheet[None], torch.ones(1, len(sheet), dtype=torch.bool), _batch(_scene()))
    extra = extra[mask]
    held = extra[:, 0] < 0.015  # beyond this, midpoints join the grip to the sheet
    assert held.sum() >= 40
    assert ((extra[held, 2] - 0.01).abs() < 0.0026).all()  # as thick as the tightest gap, centred
    cloud = torch.cat((sheet, extra))
    assert torch.cdist(sheet, cloud).topk(2, largest=False).values[:, 1].median() < 0.0045


def test_scenes_are_filled_independently_and_far_objects_get_no_grip_material() -> None:
    line = torch.stack((torch.arange(20) * 0.005 + 0.02, torch.full((20,), 0.005), torch.full((20,), 0.01)), -1)
    active = torch.ones(1, 20, dtype=torch.bool)
    alone, alone_mask = fill_particles(line[None], active, _batch(_scene()))
    far = line + 0.5
    both, mask = fill_particles(torch.stack((line, far)), active.expand(2, -1), _batch(_scene(), _scene()))
    order = lambda x: x[torch.argsort(x[:, 0] * 1e4 + x[:, 1] * 1e2 + x[:, 2])]
    torch.testing.assert_close(order(both[0][mask[0]]), order(alone[alone_mask]))
    assert (both[1][mask[1]] > 0.45).all()


def test_scenes_without_surfaces_are_accepted() -> None:
    scene = make_scene(torch.ones(1), (0.0, -9.8, 0.0))
    points = torch.rand(1, 30, 3) * 0.02
    fill_particles(points, torch.ones(1, 30, dtype=torch.bool), _batch(scene))


def _ball(radius, count=40000):
    points = torch.nn.functional.normalize(torch.randn(count, 3, generator=torch.Generator().manual_seed(0)), dim=1) * radius
    return points[points[:, 2] > -0.9 * radius]


def test_closed_shapes_are_filled_despite_holes_and_sheets_are_not() -> None:
    line = torch.arange(-0.05, 0.05, 0.0025)
    sheet = torch.cartesian_prod(line, line)
    sheet = torch.cat((sheet, 0.01 * torch.sin(40 * sheet[:, :1])), 1)
    ball = _ball(0.05)
    cloud = torch.cat((torch.cat((ball, torch.zeros(len(ball), 1)), 1),
                       torch.cat((sheet, torch.full((len(sheet), 1), 1000.0)), 1)))
    voxels = _Voxels(cloud, 2, 0.005)
    added = voxels.points(voxels.enclosed(), 0.0025)
    assert (added[:, 3] == 0).all()  # nothing for the sheet, and scenes do not mix
    inside = 4 / 3 * 3.1416 * 0.045 ** 3 / 0.0025 ** 3
    assert len(added) > 0.9 * inside
    assert added[:, :3].norm(dim=1).max() < 0.053


def test_only_thin_parts_are_filled_closely_and_weight_stays_even() -> None:
    angle, along = torch.meshgrid(torch.arange(0, 6.28, 0.25), torch.arange(0.05, 0.15, 0.0025), indexing="ij")
    leg = torch.stack((along, 0.01 * angle.cos(), 0.01 * angle.sin()), -1).flatten(0, 1)
    points = torch.cat((_ball(0.05, 6000), leg))[None]
    active = torch.ones(points.shape[:2], dtype=torch.bool)
    scene = _batch(make_scene(torch.ones(1), (0.0, -9.8, 0.0)))

    def measure(thin_spacing):
        extra, mask = fill_particles(points, active, scene, 0.0025, thin_spacing)
        every, on = torch.cat((points, extra), 1), torch.cat((active, mask), 1)
        x, volume = every[on], relative_volume(every, on, 0.0025)[on]
        # The opening left in the ball is at low z; look at the core away from it.
        body, tube = (x.norm(dim=1) < 0.03) & (x[:, 2] > -0.01), (x[:, 0] > 0.08) & (x[:, 0] < 0.13)
        return int(body.sum()), int(tube.sum()), float(volume[body].sum()), float(volume[tube].sum())

    body, tube, body_weight, tube_weight = measure(None)
    body_close, tube_close, body_weight_close, tube_weight_close = measure(0.00125)
    assert body_close == body and tube_close > 3 * tube
    assert abs(body_weight_close / body_weight - 1) < 0.05
    assert abs(tube_weight_close / tube_weight - 1) < 0.25


def test_a_resting_object_seen_from_above_reaches_its_support() -> None:
    top = torch.cartesian_prod(torch.arange(16) * 0.0025, torch.arange(16) * 0.0025, torch.tensor([0.02]))
    active = torch.ones(2, len(top), dtype=torch.bool)
    scenes = _batch(*(make_scene(torch.ones(1), (0.0, 0.0, -9.8), plane=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
                                 underside_hidden=hidden) for hidden in (True, False)))
    extra, mask = fill_particles(torch.stack((top, top)), active, scenes)
    below = extra[0][mask[0]]
    assert below[:, 2].min() == pytest.approx(0.00125, abs=1e-5) and below[:, 2].max() < 0.021
    assert not mask[1].any()
