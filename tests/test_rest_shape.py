import pytest
import torch

from joint_training.rest_shape import bent_from_rest


def lattice(*sizes, step=0.0025):
    return torch.cartesian_prod(*[(torch.arange(round(size / step)) + 0.5) * step - size / 2 for size in sizes])


def rolled(points, radius):
    """Points bent about an axis along z at the distance ``radius`` above them; x runs along the bend."""
    angle, height = points[:, 0] / radius, radius - points[:, 1]
    return torch.stack((height * angle.sin(), radius - height * angle.cos(), points[:, 2]), 1)


def on(points):
    return torch.ones(1, len(points), dtype=torch.bool)


@pytest.mark.parametrize("width, thickness", [(0.01, 0.01), (0.1, 0.005)])  # a cord and a sheet
def test_a_bent_thin_body_is_stretched_outside_and_squeezed_inside(width, thickness):
    flat, radius = lattice(0.16, thickness, width), 0.06
    middle = flat[:, 0].abs() < 0.04
    bent = bent_from_rest(rolled(flat, radius)[None], on(flat))[0][middle]
    angle = flat[middle, 0] / radius
    along = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), 1)
    stretch = torch.einsum("ni,nij,nj->n", along, bent, along)
    torch.testing.assert_close(stretch, 1 - flat[middle, 1] / radius, atol=0.02, rtol=0)
    straight = bent_from_rest(flat[None], on(flat))[0][middle]
    torch.testing.assert_close(straight, torch.eye(3).expand_as(straight), atol=0.01, rtol=0)


def test_thick_bodies_keep_their_shape_and_scenes_do_not_mix() -> None:
    ball = lattice(0.08, 0.08, 0.08, step=0.005)
    ball = ball[ball.norm(dim=1) < 0.04]
    inside = ball.norm(dim=1) < 0.02
    eye = torch.eye(3).expand(int(inside.sum()), 3, 3)
    torch.testing.assert_close(bent_from_rest(ball[None], on(ball))[0][inside], eye)
    cord = rolled(lattice(0.16, 0.01, 0.01), 0.06)
    alone = bent_from_rest(cord[None], on(cord))[0]
    both = bent_from_rest(torch.stack((cord, cord + 0.01)), on(cord).expand(2, -1))
    torch.testing.assert_close(both[0], alone, atol=0.02, rtol=0)
    torch.testing.assert_close(both[1], alone, atol=0.03, rtol=0)
