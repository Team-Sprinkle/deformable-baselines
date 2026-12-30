import pytest
import torch

from joint_training.data.scene import make_bodies, make_scene
from joint_training.data.depth_noise import without_depth_noise
from joint_training.particle_fill import _Voxels, fill_particles, relative_volume, restore_hidden_volume


def _scene():
    return make_scene(torch.ones(1), (0.0, -9.8, 0.0))


def _batch(*scenes):
    return {key: torch.stack([scene[key] for scene in scenes]) for key in scenes[0]}


def test_sparse_sheets_are_filled() -> None:
    sheet = torch.cartesian_prod(torch.arange(12) * 0.005 + 0.02, torch.tensor([0.005]), torch.arange(8) * 0.005 - 0.01)
    extra, mask = fill_particles(sheet[None], torch.ones(1, len(sheet), dtype=torch.bool), _batch(_scene()))
    cloud = torch.cat((sheet, extra[mask]))
    assert torch.cdist(sheet, cloud).topk(2, largest=False).values[:, 1].median() < 0.0045
    assert cloud[:, 1].std() < 1e-6 and (cloud.amin(0) >= sheet.amin(0) - 1e-6).all()  # nothing beyond the sheet


@pytest.mark.parametrize("apart", [0.002, 0.004, 0.007])
def test_gaps_are_closed_in_proportion_to_the_spacing_of_the_points(apart) -> None:
    from joint_training.particle_fill import densify

    line = torch.arange(12) * apart
    sheet = torch.cartesian_prod(line, torch.zeros(1), line)
    fold = sheet + torch.tensor([0.0, 3 * apart, 0.0])
    cloud = torch.cat((torch.cat((sheet, fold)), torch.zeros(2 * len(sheet), 1)), 1)
    added = densify(cloud, 0.0025)
    assert (torch.minimum(added[:, 1].abs(), (added[:, 1] - 3 * apart).abs()) < 1e-6).all()  # nothing between the folds
    whole = torch.cat((cloud, added))[:, :3]
    assert torch.cdist(whole, whole).topk(2, largest=False).values[:, 1].max() < 0.0043


def test_scenes_are_filled_independently() -> None:
    line = torch.stack((torch.arange(20) * 0.005 + 0.02, torch.full((20,), 0.005), torch.full((20,), 0.01)), -1)
    active = torch.ones(1, 20, dtype=torch.bool)
    alone, alone_mask = fill_particles(line[None], active, _batch(_scene()))
    both, mask = fill_particles(torch.stack((line, line + 0.5)), active.expand(2, -1), _batch(_scene(), _scene()))
    order = lambda x: x[torch.argsort(x[:, 0] * 1e4 + x[:, 1] * 1e2 + x[:, 2])]
    torch.testing.assert_close(order(both[0][mask[0]]), order(alone[alone_mask]))
    assert (both[1][mask[1]] > 0.45).all()


def test_scenes_without_bodies_are_accepted() -> None:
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


def test_what_is_seen_from_above_is_completed_to_its_real_thickness() -> None:
    """The upper half of a bar becomes round, held or lying; a sheet stays thin; nothing passes the support."""
    angle, along = torch.meshgrid(torch.linspace(0, 3.1416, 40), torch.arange(0, 0.12, 0.002), indexing="ij")
    bar = torch.stack((along, 0.015 * angle.cos(), 0.015 * angle.sin()), -1).flatten(0, 1)
    sheet = torch.cartesian_prod(torch.arange(60) * 0.002, torch.arange(40) * 0.002, torch.tensor([0.003]))
    up = lambda height: torch.tensor([0.0, 0.0, height])
    clouds = [bar + up(0.2), bar + up(0.015), bar + up(0.005), sheet, sheet + up(0.2)]
    count = max(map(len, clouds))
    points = torch.stack([torch.cat((cloud, cloud[:1].expand(count - len(cloud), 3))) for cloud in clouds])
    active = torch.arange(count)[None] < torch.tensor([len(cloud) for cloud in clouds])[:, None]
    seen_from_above = make_scene(torch.ones(1), (0.0, 0.0, -9.8), plane=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), underside_hidden=True)
    extra, mask = fill_particles(points, active, _batch(*[seen_from_above] * len(clouds)))
    every, on = torch.cat((points, extra), 1), torch.cat((active, mask), 1)
    volume = (relative_volume(every, on, 0.0025) * on).sum(1) * 0.0025**3
    lowest = every[..., 2].masked_fill(~on, torch.inf).amin(1)
    full = 3.1416 * 0.015**2 * 0.12
    assert volume[:2].tolist() == pytest.approx([full, full], rel=0.25)
    assert lowest[:2].tolist() == pytest.approx([0.185, 0.0], abs=0.004)
    assert volume[2] < 0.9 * volume[0] and lowest[2] >= 0
    assert (volume[3:] < 0.12 * 0.08 * 0.005).all()


def test_depth_noise_is_removed_from_sheets_and_round_shapes_stay() -> None:
    torch.manual_seed(0)
    sheet = torch.rand(4000, 3) * torch.tensor([0.2, 0.0, 0.2])
    sheet[:, 1] = 0.002 * torch.randn(4000)
    assert without_depth_noise(sheet, 0.003)[:, 1].std() < 0.001
    angle = torch.rand(4000) * torch.pi
    bar = torch.stack((0.012 * angle.cos(), 0.012 * angle.sin(), torch.rand(4000) * 0.2), 1)
    assert without_depth_noise(bar, 0.003)[:, :2].norm(dim=1).mean().item() == pytest.approx(0.012, abs=2e-4)
    cord = torch.stack((0.003 * (2 * angle).cos(), 0.003 * (2 * angle).sin(), torch.rand(4000) * 0.2), 1)
    torch.testing.assert_close(without_depth_noise(cord, 0.003), cord)


def test_what_a_gripper_hides_gets_the_material_of_the_rest() -> None:
    # A strip along x that was seen at a fifth of its width under the gripper around x = 0.
    strip = torch.cartesian_prod(torch.arange(-40, 41) * 0.0025, torch.tensor([0.0]), torch.arange(-4, 5) * 0.0025)
    seen = (strip[:, 0].abs() > 0.008) | (strip[:, 2].abs() < 0.001)
    box = torch.tensor([[1.0, 0, 0, 0.005], [-1, 0, 0, 0.005], [0, 1, 0, 0.005], [0, -1, 0, 0.005], [0, 0, 1, 0.02], [0, 0, -1, 0.02]])
    bodies = lambda y: make_bodies(torch.eye(3).expand(2, 1, 3, 3), torch.tensor([[[0.0, y, 0.0]]]).expand(2, 1, 3), box[None])
    held, away = (make_scene(torch.ones(1), (0.0, -9.8, 0.0), bodies=bodies(y)) for y in (0.006, 0.5))
    points, active = strip[None].expand(2, -1, 3), seen[None].expand(2, -1)
    before = relative_volume(points, active, 0.0025)
    after = restore_hidden_volume(points, active, before, _batch(held, away), 0.01)
    under = seen & (strip[:, 0].abs() < 0.006)
    assert (after[0, under] > 1.5 * before[0, under]).all()
    far = seen & (strip[:, 0].abs() > 0.03)
    torch.testing.assert_close(after[0, far], before[0, far])
    torch.testing.assert_close(after[1], before[1])  # nothing near it: unchanged
    alone = restore_hidden_volume(points[:1], active[:1], before[:1], _batch(held), 0.01)
    torch.testing.assert_close(alone[0], after[0])


def test_what_two_pads_hide_is_continued_between_them_and_only_there():
    from joint_training.particle_fill import between_pads

    grid = (torch.arange(20) + 0.5) * 0.0025
    sheet = torch.cartesian_prod(grid + 0.038, grid - 0.025, torch.tensor([0.0]))  # ends 6 mm before the pads, which reach to 32 mm
    turn, pad = torch.eye(3).repeat(2, 1, 1), torch.tensor([[0.032, 0.0125, 1.0], [0.032, 0.0125, -1.0]])
    face = torch.tensor([[0.0, 0.0, -0.0015], [0.0, 0.0, 0.0015]])
    new = between_pads(sheet, turn, face, pad, 0.0025)
    held = new[new[:, 0] < 0.032]
    assert len(held) > 20 and held[:, 0].min() > 0.022 and held[:, 1].abs().max() < 0.0135 and held[:, 2].abs().max() < 0.0015
    whole = torch.cat((sheet, new))
    assert torch.cdist(new, whole).fill_diagonal_(1).topk(2, largest=False).values.max() < 0.005  # no gap on the way
    assert not len(between_pads(whole, turn, face, pad, 0.0025))  # there is something between them now
    assert not len(between_pads(sheet + torch.tensor([0.03, 0.0, 0.0]), turn, face, pad, 0.0025))  # nothing near


def test_what_is_continued_goes_around_the_fingers():
    from joint_training.particle_fill import between_pads

    grid = (torch.arange(12) + 0.5) * 0.0025
    hanging = torch.cartesian_prod(torch.tensor([0.034]), grid - 0.015, -grid - 0.006)  # below the lower finger, just before its tip
    turn, pad = torch.eye(3).repeat(2, 1, 1), torch.tensor([[0.032, 0.0125, 1.0], [0.032, 0.0125, -1.0]])
    new = between_pads(hanging, turn, torch.tensor([[0.0, 0.0, -0.0015], [0.0, 0.0, 0.0015]]), pad, 0.0025)
    over_the_pad = (new[:, 0].abs() < 0.032) & (new[:, 1].abs() < 0.0125)
    assert over_the_pad.sum() > 10 and new[over_the_pad, 2].abs().max() < 0.0015
