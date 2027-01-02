import pytest
import torch

pytest.importorskip("warp")

from joint_training.data.scene import box_planes
from joint_training.scene_mpm import Scene
from joint_training.surroundings import BELOW_M, follow_nearest, objects_from_masks, table_points


def standing(normal, carried=0.1):
    """One scene on a plane through the origin, with a hand that moves by ``carried``."""
    position = torch.zeros(1, 3, 1, 3)
    position[0, -1, 0, 0] = carried
    return Scene(
        intervals_s=torch.ones(1, 2), gravity=torch.zeros(1, 3), plane_point=torch.zeros(1, 3), plane_normal=torch.tensor([normal]), plane_friction=torch.ones(1),
        body_rotation=torch.eye(3).expand(1, 3, 1, 3, 3), body_position=position, body_planes=box_planes(-torch.ones(1, 3), torch.ones(1, 3))[None])


@pytest.mark.parametrize("normal", [(0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.6, 0.8, 0.0)])
def test_the_table_lies_under_wherever_the_object_is_carried(normal) -> None:
    scene = standing(normal)
    up = scene.plane_normal[0]
    still, lower = table_points(scene, 0.02 * torch.rand(1, 50, 3) + 0.02 * up, torch.ones(1, 50, dtype=torch.bool), 0.0025)
    points = still.position[0, still.there[0]]
    torch.testing.assert_close(points @ up, torch.full((len(points),), -0.00125), atol=1e-6, rtol=0)  # the surface of their balls is the plane
    assert (points.amax(0) - points.amin(0)).norm() > 0.3 and torch.cdist(points[:1], points[1:]).min() == pytest.approx(0.0025, abs=1e-5)
    torch.testing.assert_close(lower.plane_point[0], -BELOW_M * up)
    torch.testing.assert_close(still.normal[0, 0], up)
    assert scene.plane_point.abs().max() == 0, "the scene that was given stays as it is"


def test_a_scene_without_a_support_gets_no_table() -> None:
    still, _ = table_points(standing((0.0, 0.0, 0.0)), torch.rand(1, 5, 3), torch.ones(1, 5, dtype=torch.bool), 0.0025)
    assert not still.there.any()


def test_views_vote_for_the_object_of_each_point() -> None:
    # Two objects side by side, and three cameras that look at them along z. One takes them for one, as masks go wrong.
    left, right = torch.rand(40, 3) * 0.1 + torch.tensor([-0.15, 0.0, 1.0]), torch.rand(40, 3) * 0.1 + torch.tensor([0.05, 0.0, 1.0])
    behind = torch.tensor([[-0.1, 0.05, 2.0]]) * torch.tensor([2 / 1.05, 2 / 1.05, 1.0])  # of the right one, but hidden by the left
    points, active = torch.cat((left, right, behind, torch.zeros(1, 3)))[None], torch.ones(1, 82, dtype=torch.bool)
    active[0, -1] = False
    masks = torch.zeros(1, 3, 100, 100, dtype=torch.uint8)
    masks[:, :, :, :50], masks[:, :, :, 50:] = 1, 2
    masks[:, 2] = 1
    camera = torch.eye(4).expand(1, 3, 4, 4)
    number = objects_from_masks(points, active, masks, torch.tensor([200.0, 200.0, 50.0, 50.0]).expand(1, 3, 4), camera)[0]
    assert (number[:40] == 0).all() and (number[40:80] == 1).all() and number[-1] == -1
    assert number[80] in (0, 1)


def test_what_nobody_tells_follows_its_nearest() -> None:
    points = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [0.9, 0, 0], [5, 0, 0]]])
    told, active = torch.tensor([[True, True, False, False]]), torch.tensor([[True, True, True, False]])
    assert follow_nearest(torch.tensor([[3, 7, 0, 0]]), told, points, active).tolist() == [[3, 7, 7, -1]]
    with pytest.raises(ValueError, match="No view"):
        follow_nearest(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.bool), points, active)
