import pytest
import torch

pytest.importorskip("warp")
if not torch.cuda.is_available():
    pytest.skip("Scene MPM tests need CUDA", allow_module_level=True)

from joint_training.data.scene import box_planes
from joint_training.scene_mpm import Scene, SceneMPMConfig, simulate

CUDA = "cuda:0"
CONFIG = SceneMPMConfig(density=1000.0, segment_substeps=8)
# Finite differences in E or nu must not change the number of substeps.
FIXED = SceneMPMConfig(density=1000.0, segment_substeps=8, substeps_per_frame=60)


def block(size=(0.03, 0.02, 0.02), spacing=0.0025, low=(0.0, 0.0, 0.0)):
    axes = [(torch.arange(round(s / spacing)) + 0.5) * spacing + o for s, o in zip(size, low)]
    return torch.cartesian_prod(*axes).float().to(CUDA)


FINGER = 0.01  # half the thickness of a finger


def scene(frames, *, batch=1, interval=0.01, boxes=(), gravity=(0.0, -9.8, 0.0), floor=None):
    """``boxes`` are the half sizes of bodies that start at the origin."""
    count = len(boxes)
    size = torch.tensor(boxes).reshape(-1, 3)
    return Scene(
        intervals_s=torch.full((batch, frames - 1), interval, device=CUDA),
        gravity=torch.tensor(gravity, device=CUDA).expand(batch, 3).clone(),
        plane_point=torch.tensor([0.0, floor or 0.0, 0.0], device=CUDA).expand(batch, 3).clone(),
        plane_normal=torch.tensor([0.0, 0.0 if floor is None else 1.0, 0.0], device=CUDA).expand(batch, 3).clone(),
        plane_friction=torch.full((batch,), 0.3, device=CUDA),
        body_rotation=torch.eye(3, device=CUDA).expand(batch, frames, count, 3, 3).clone(),
        body_position=torch.zeros(batch, frames, count, 3, device=CUDA),
        body_planes=box_planes(-size, size).to(CUDA).expand(batch, count, 6, 4).clone(),
        body_index=torch.arange(count, device=CUDA).expand(batch, count).clone(),
        friction=torch.full((batch, count), 1.0, device=CUDA), force_n=torch.full((batch, frames, count), 5.0, device=CUDA),
        grip_parts=torch.zeros(batch, 0, 2, dtype=torch.long, device=CUDA), grip_half_m=torch.zeros(batch, 0, 2, device=CUDA),
    )


def gripped(frames, lift=0.004, faces=(0.0, 0.02), **kwargs):
    """Two fingers hold the left end of a block along z and move up. ``faces`` is where their pads are."""
    s = scene(frames, boxes=[(0.007, 0.012, FINGER)] * 2, **kwargs)
    for index, (z, n) in enumerate(zip(faces, (1.0, -1.0))):
        s.body_position[:, :, index] = torch.tensor([0.005, 0.01, z - n * FINGER], device=CUDA)
        s.body_position[:, :, index, 1] += torch.linspace(0, lift, frames, device=CUDA)
    return s


def values(*v):
    return torch.tensor(v, device=CUDA)


def test_free_fall_uses_each_scene_interval_and_gravity():
    x = block()[None].expand(2, -1, -1)
    s = scene(4, batch=2)
    s.intervals_s[1] *= 2
    out = simulate(x, values(2e4, 2e4), values(0.3, 0.3), s, CONFIG)["positions"]
    drop = (out[:, -1] - x).mean(1)[:, 1]
    torch.testing.assert_close(drop, -0.5 * 9.8 * values(0.03, 0.06) ** 2, rtol=0.02, atol=0)


def test_floor_stops_a_falling_block():
    x = block(low=(0, 0.002, 0))
    out = simulate(x[None], values(5e4), values(0.3), scene(12, floor=0.0), CONFIG)["positions"]
    assert out[0, -1, :, 1].min() > -0.006


def test_fingers_lift_and_release_when_they_open():
    s = gripped(10, lift=0.01)
    s.body_position[:, 6:, 1, 2] += 0.02
    s.body_position[:, 6:, 0, 2] -= 0.02
    s.force_n[:, 5:] = 0  # nothing presses the fingers together any more
    out = simulate(block()[None], values(1e5), values(0.3), s, CONFIG)["positions"][0]
    held = block()[:, 0] < 0.01
    lift = (out[5] - out[0])[held, 1].mean()
    assert lift.item() == pytest.approx(0.01 * 5 / 9, abs=4e-4)
    assert (out[9] - out[8])[held].norm(dim=-1).mean() > 0  # free again
    assert (out[9] - out[6])[held, 2].abs().mean() < 0.002  # neither finger drags it along


def test_a_body_that_arrives_later_pushes() -> None:
    s = scene(12, boxes=[(0.01, 0.02, 0.02)])
    s.gravity[:] = 0
    s.body_position[:] = torch.tensor([-0.03, 0.01, 0.01], device=CUDA)
    s.body_position[:, :, 0, 0] += torch.linspace(0, 0.03, 12, device=CUDA)  # its face starts 2 cm away and ends 1 cm inside
    x = block()
    out = simulate(x[None], values(1e5), values(0.3), s, CONFIG)["positions"][0]
    assert (out[3] - out[0]).norm(dim=-1).max() < 1e-6
    assert (out[-1] - out[0])[:, 0].mean() > 0.005


@pytest.mark.parametrize("offset", [0.0, 0.001, 0.002, 0.003, 0.004])
def test_a_grip_narrower_than_a_grid_cell_holds_wherever_the_grid_lies(offset):
    x = block(size=(0.06, 0.02, 0.005), spacing=0.0025)
    s = gripped(16, lift=0.03)
    closing = torch.linspace(0, 1, 16, device=CUDA).mul(4).clamp(max=1) * 0.002  # 5 mm down to 1 mm
    s.body_position[:, :, 0, 2] = closing - FINGER
    s.body_position[:, :, 1, 2] = 0.005 - closing + FINGER
    s.body_position[..., 2] += offset
    x = x + values(0.0, 0.0, offset)
    out = simulate(x[None], values(3e5), values(0.3), s, CONFIG)
    held = x[:, 0] < 0.009
    lift = (out["positions"][0, -1] - x)[held, 1].median().item()
    assert lift == pytest.approx(0.03, abs=0.002)


def test_scenes_in_a_batch_do_not_affect_each_other():
    x = block()[None]
    alone = simulate(x, values(3e4), values(0.3), gripped(4), CONFIG)["positions"][0]
    both = gripped(4, batch=2)
    both.body_position[1] += 0.003
    padded = torch.cat((x, x), 0)
    together = simulate(padded, values(3e4, 3e4), values(0.3, 0.3), both, CONFIG)["positions"][0]
    torch.testing.assert_close(alone, together, atol=3e-5, rtol=0)


def loss_of(E, x=None, nu=None, frames=4, floor=None):
    x = block()[None] if x is None else x
    out = simulate(x, E, values(0.3) if nu is None else nu, gripped(frames, floor=floor), FIXED)
    target = out["positions"][:, 0].detach() + values(0.0, 0.002, 0.0)
    weight = 1 + torch.arange(x.shape[1], device=CUDA) / x.shape[1]
    return (((out["positions"][:, 1:] - target[:, None]) * 1e3).square().sum(-1) * weight).mean() + 10 * (out["deformation"][:, -1, :, 0, 1]).mean()


@pytest.mark.parametrize("floor", [None, 0.0])
def test_material_gradients_match_finite_differences(floor):
    E, nu = values(4e4).requires_grad_(), values(0.3).requires_grad_()
    loss_of(E, nu=nu, floor=floor).backward()
    with torch.no_grad():
        dE = (loss_of(values(4e4 * 1.02), floor=floor) - loss_of(values(4e4 * 0.98), floor=floor)) / (4e4 * 0.04)
        dn = (loss_of(values(4e4), nu=values(0.306), floor=floor) - loss_of(values(4e4), nu=values(0.294), floor=floor)) / 0.012
    print("E", E.grad.item(), dE.item(), "nu", nu.grad.item(), dn.item())
    assert E.grad.item() == pytest.approx(dE.item(), rel=0.05)
    assert nu.grad.item() == pytest.approx(dn.item(), rel=0.05)


def test_position_gradient_matches_a_finite_difference():
    x = block()[None]
    direction = torch.sin(x * 200 + 0.3)
    leaf = x.clone().requires_grad_()
    loss_of(values(4e4), x=leaf).backward()
    # The target moves with x0, so compare the same detached-target loss on both sides.
    target = x + values(0.0, 0.002, 0.0)
    weight = 1 + torch.arange(x.shape[1], device=CUDA) / x.shape[1]

    def value(points):
        out = simulate(points, values(4e4), values(0.3), gripped(4), FIXED)
        return (((out["positions"][:, 1:] - target[:, None]) * 1e3).square().sum(-1) * weight).mean() + 10 * out["deformation"][:, -1, :, 0, 1].mean()

    with torch.no_grad():
        numeric = (value(x + 2e-5 * direction) - value(x - 2e-5 * direction)) / 4e-5
    assert (leaf.grad * direction).sum().item() == pytest.approx(numeric.item(), rel=0.1)


def test_segment_length_does_not_change_the_gradient():
    grads = []
    for length in (5, 64):
        E = values(4e4).requires_grad_()
        out = simulate(block()[None], E, values(0.3), gripped(4), SceneMPMConfig(density=1000.0, segment_substeps=length))
        (out["positions"][:, -1] * 1e3).square().mean().backward()
        grads.append(E.grad.item())
    assert grads[0] == pytest.approx(grads[1], rel=1e-3)


def test_the_gradient_holds_when_fingers_close_while_lifting():
    s = gripped(4, lift=0.006)
    squeeze = torch.linspace(0, 0.002, 4, device=CUDA)
    s.body_position[:, :, 0, 2] += squeeze
    s.body_position[:, :, 1, 2] -= squeeze
    x = block()[None]

    def value(E):
        out = simulate(x, E, values(0.3), s, FIXED)["positions"]
        return ((out[:, 1:].double() - x[:, None].double()) * 1e3).square().sum(-1).mean()

    E = values(4e4).requires_grad_()
    value(E).backward()
    with torch.no_grad():
        numeric = (value(values(4e4 * 1.02)) - value(values(4e4 * 0.98))) / (4e4 * 0.04)
    assert E.grad.item() == pytest.approx(numeric.item(), rel=0.05)


def test_splitting_particles_with_their_volume_changes_nothing() -> None:
    x = block()
    whole = simulate(x[None], values(1e5), values(0.3), gripped(4), CONFIG)["positions"][0]
    split = torch.cat((x, x[::2]))
    volume = torch.ones(len(split), device=x.device)
    volume[:len(x)][::2] = 0.5
    volume[len(x):] = 0.5
    out = simulate(split[None], values(1e5), values(0.3), gripped(4), CONFIG, volume=volume[None])["positions"][0]
    assert (out[:, :len(x)] - whole).norm(dim=-1).max() < 1e-4


def test_a_balanced_first_frame_stays_until_its_support_goes() -> None:
    # A beam held at one end that droops by centimetres when treated as unloaded.
    x = block((0.10, 0.02, 0.02))
    droop = lambda balanced, s: simulate(x[None], values(2e5), values(0.3), s, SceneMPMConfig(
        density=1000.0, start_in_equilibrium=balanced))["positions"][0, :, :, 1]
    held = gripped(12, lift=0.0)
    move = lambda y: (y[-1] - y[0])[x[:, 0] > 0.09].mean().abs()
    sagging = move(droop(False, held))
    assert sagging > 0.01
    assert move(droop(True, held)) < 0.05 * sagging
    free = droop(True, scene(12))
    torch.testing.assert_close((free[-1] - free[0]).mean().item(), -0.5 * 9.8 * 0.11 ** 2, rtol=0.05, atol=0)


def test_a_balanced_block_rests_on_its_support() -> None:
    x = block((0.06, 0.01, 0.02), low=(0.0, 0.0, 0.0))
    s = scene(3, floor=0.0)
    out = simulate(x[None], values(1e5), values(0.3), s, SceneMPMConfig(density=1000.0, start_in_equilibrium=True))["positions"][0]
    assert (out[-1] - out[0]).norm(dim=-1).max() < 0.0005


def test_a_body_carries_what_is_inside_it_and_keeps_the_gradient() -> None:
    s = scene(4, boxes=[(FINGER,) * 3])
    s.body_position[:] = torch.tensor([0.0, 0.01, 0.01], device=CUDA)
    s.body_position[:, :, 0, 1] += torch.linspace(0, 0.006, 4, device=CUDA)
    x = block()

    def loss(E):
        out = simulate(x[None], E, values(0.3), s, FIXED)["positions"][0]
        return out, ((out[-1] - x) ** 2).sum(-1).mean() * 1e6

    E = values(5e4).requires_grad_()
    out, value = loss(E)
    held = ((x - s.body_position[0, 0, 0]).abs() < FINGER).all(-1)
    torch.testing.assert_close((out[-1] - x)[held, 1].mean().item(), 0.006, rtol=0.1, atol=0)
    assert (out[-1] - x)[~held, 1].mean() > 0.003  # the rest is pulled along through the grid
    value.backward()
    with torch.no_grad():
        numeric = (loss(values(5.1e4))[1] - loss(values(4.9e4))[1]) / 2e3
    torch.testing.assert_close(E.grad[0], numeric, rtol=0.1, atol=0)


def test_the_grid_reaches_as_far_as_a_scene_can_fall() -> None:
    x = block()
    s = scene(12)
    fallen = simulate(x[None], values(1e5), values(0.3), s, FIXED)["positions"][0, -1] - x
    time = s.intervals_s.sum().item()
    torch.testing.assert_close(fallen[:, 1].mean().item(), -0.5 * 9.8 * time**2, rtol=0.05, atol=0)
    assert fallen[:, 1].std() < 1e-4


def test_a_grip_thinner_than_a_cell_carries_a_sheet() -> None:
    s = gripped(8, faces=(0.0113, 0.0133))  # no grid node lies between the pads
    x = block(size=(0.03, 0.02, 0.0025), spacing=0.00125, low=(0.0, 0.0, 0.0111))
    volume = torch.full((1, len(x)), 0.00125**3, device=CUDA)
    moved = simulate(x[None], values(1e6), values(0.3), s, CONFIG, volume=volume)["positions"][0, -1] - x
    held = (x[:, 0] > 0.002) & (x[:, 0] < 0.008)
    torch.testing.assert_close(moved[held, 1].mean().item(), 0.004, rtol=0.05, atol=0)


def test_stress_stops_at_the_yield_stress_and_the_gradient_stays_right() -> None:
    x = block()
    s = gripped(8, lift=0.03)
    s.gravity[:] = 0

    def end(E, limit):
        return simulate(x[None], E, values(0.3), s, FIXED, yield_stress_pa=values(limit))

    def stress(out):
        """Von Mises stress of every particle."""
        f = out["deformation"][0, -1].double()
        u, sigma, _ = torch.linalg.svd(f)
        tau = 2 * 5e4 / 2.6 * (sigma**2 - sigma)
        return ((tau - tau.mean(-1, keepdim=True)).norm(dim=-1) * 1.5**0.5)

    elastic, plastic = stress(end(values(5e4), torch.inf)), stress(end(values(5e4), 50.0))
    assert elastic.quantile(0.9) > 100.0
    assert plastic.max() < 55.0
    torch.testing.assert_close(end(values(5e4), 1e9)["positions"], end(values(5e4), torch.inf)["positions"], rtol=0, atol=1e-6)
    E = values(5e4).requires_grad_()
    loss = lambda e: ((end(e, 50.0)["positions"][0, -1] - x)[:, 1] * x[:, 0]).double().mean() * 1e6
    loss(E).backward()
    with torch.no_grad():
        numeric = [float((loss(values(5e4 + h)) - loss(values(5e4 - h))) / (2 * h)) for h in (250.0, 1000.0)]
    torch.testing.assert_close(E.grad[0].item(), numeric[1], rtol=0.1, atol=0)


def test_each_scene_has_its_own_density() -> None:
    x = block()[None].expand(2, -1, -1)
    out = simulate(x, values(5e4, 1e5), values(0.3, 0.3), scene_pair(), FIXED, density=values(1000.0, 2000.0))["positions"]
    torch.testing.assert_close(out[0], out[1], rtol=0, atol=2e-5)  # only E / density matters to an elastic object
    other = simulate(x, values(5e4, 5e4), values(0.3, 0.3), scene_pair(), FIXED, density=values(1000.0, 2000.0))["positions"]
    assert (other[0] - other[1]).norm(dim=-1).max() > 1e-4


def scene_pair():
    return gripped(8, batch=2)


def test_a_turning_body_turns_what_it_holds() -> None:
    s = scene(6, boxes=[(0.05, 0.05, 0.05)])
    s.gravity[:] = 0
    x = block()
    middle = x.mean(0)
    s.body_position[:] = middle
    angle = torch.linspace(0, 0.5, 6, device=CUDA)
    s.body_rotation[0, :, 0, 0, 0] = s.body_rotation[0, :, 0, 1, 1] = angle.cos()
    s.body_rotation[0, :, 0, 1, 0], s.body_rotation[0, :, 0, 0, 1] = angle.sin(), -angle.sin()
    out = simulate(x[None], values(5e4), values(0.3), s, CONFIG)["positions"][0]
    torch.testing.assert_close(out[-1], (x - middle) @ s.body_rotation[0, -1, 0].T + middle, rtol=0, atol=2e-4)


def test_friction_and_force_decide_when_a_held_block_slips() -> None:
    def drop(friction, force):
        s = gripped(12, lift=0.0)
        s.friction[:], s.force_n[:] = friction, force
        x = block()
        return (x - simulate(x[None], values(1e5), values(0.3), s, CONFIG)["positions"][0, -1])[:, 1].mean().item()

    # The block weighs 0.118 N. Two pads carry 2 * friction * force.
    assert drop(0.5, 0.24) < 0.002
    assert drop(0.5, 0.06) > 0.02  # half its weight: it falls at half of g, 30 mm in 0.11 s
    assert drop(1.0, 5.0) == pytest.approx(drop(1.0, 50.0), abs=1e-4)  # firm enough is firm enough


def holding(frames, lift=0.01):
    """The two fingers of ``gripped`` without friction or force, but as a grip that holds what is between them."""
    s = gripped(frames, lift=lift)
    s.friction[:], s.force_n[:] = 0, 0
    s.body_position[:, :, 0, 2], s.body_position[:, :, 1, 2] = 0.0, 0.02  # a grip lies at the closing faces
    s.body_planes[:, 0, 2, 3], s.body_planes[:, 0, 5, 3] = 2 * FINGER, 0.0
    s.body_planes[:, 1, 2, 3], s.body_planes[:, 1, 5, 3] = 0.0, 2 * FINGER
    s.grip_parts = torch.tensor([[[0, 1]]], device=CUDA)
    s.grip_half_m = torch.tensor([[[0.007, 0.012]]], device=CUDA)
    return s


def between(x):
    return (x[:, 0] < 0.012) & (x[:, 2] > 0) & (x[:, 2] < 0.02)


def test_what_a_grip_holds_moves_exactly_with_it() -> None:
    s, x = holding(10), block()
    angle = torch.linspace(0, 0.5, 10, device=CUDA)
    turn = torch.eye(3, device=CUDA).repeat(10, 1, 1)
    turn[:, 0, 0], turn[:, 0, 1], turn[:, 1, 0], turn[:, 1, 1] = angle.cos(), -angle.sin(), angle.sin(), angle.cos()
    s.body_rotation[0] = turn[:, None]
    out = simulate(x[None], values(1e5), values(0.3), s, CONFIG)["positions"][0]
    held, middle = between(x), s.body_position[0].mean(1)
    expected = (x[held] - middle[0]) @ turn[-1].T + middle[-1]
    torch.testing.assert_close(out[-1, held], expected, atol=2e-5, rtol=0)
    assert (out[-1] - x)[~held, 1].mean() > 0.005  # the rest is pulled along


def test_a_grip_lets_go_when_it_opens() -> None:
    s, x = holding(16, lift=0.0), block()
    s.body_position[:, 5:, 0, 2] -= 0.01
    s.body_position[:, 5:, 1, 2] += 0.01
    out = simulate(x[None], values(1e5), values(0.3), s, CONFIG)["positions"][0]
    held = between(x)
    torch.testing.assert_close(out[4, held], x[held], atol=1e-5, rtol=0)
    assert (x - out[-1])[held, 1].mean() > 0.02


def test_gradient_with_a_grip_matches_finite_differences() -> None:
    s, x = holding(6), block()[None]

    def loss(E):
        out = simulate(x, E, values(0.3), s, FIXED)["positions"]
        return (out[0, -1, :, 1] * x[0, :, 0]).sum() * 1e3

    E = values(3e4).requires_grad_()
    loss(E).backward()
    with torch.no_grad():
        slope = (loss(values(3.06e4)) - loss(values(2.94e4))) / 0.12e4  # the slope itself changes fast with E
    assert E.grad.item() == pytest.approx(slope.item(), rel=0.1)


def test_a_bent_cord_straightens_by_itself() -> None:
    from joint_training.rest_shape import bent_from_rest
    x = block((0.12, 0.01, 0.01), low=(-0.06, -0.005, -0.005))
    angle, height = x[:, 0] / 0.06, 0.06 - x[:, 1]
    x = torch.stack((height * angle.sin(), 0.06 - height * angle.cos(), x[:, 2]), 1)
    bent = bent_from_rest(x[None], torch.ones(1, len(x), dtype=torch.bool, device=CUDA))
    s = scene(16, gravity=(0.0, 0.0, 0.0))
    rise = lambda out: (out[:, x[:, 0].abs() > 0.045, 1].mean(1) - out[:, x[:, 0].abs() < 0.01, 1].mean(1))
    start = rise(x[None])[0]
    kept = simulate(x[None], values(1e5), values(0.3), s, CONFIG)["positions"][0]
    assert rise(kept)[-1].item() == pytest.approx(start.item(), rel=0.02)
    out = simulate(x[None], values(1e5), values(0.3), s, CONFIG, bent=bent)
    assert rise(out["positions"][0]).min().item() < 0.35 * start.item()
    torch.testing.assert_close(out["deformation"][0, 0], torch.eye(3, device=CUDA).expand(len(x), 3, 3), atol=1e-5, rtol=0)
