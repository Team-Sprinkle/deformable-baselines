from dataclasses import replace
import pytest
import torch

pytest.importorskip("warp")
if not torch.cuda.is_available():
    pytest.skip("Scene MPM tests need CUDA", allow_module_level=True)

from joint_training.data.scene import box_planes
from joint_training.meeting import Still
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
    )


def gripped(frames, lift=0.004, faces=(0.0, 0.02), **kwargs):
    """Two fingers hold the left end of a block along z and move up. ``faces`` is where their pads are, 1.25 mm
    in front of the outermost particles, which the pads press in to touch."""
    faces = (faces[0] + 0.00125, faces[1] - 0.00125)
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


def test_what_touches_a_finger_follows_it_and_is_not_let_go():
    s = gripped(10, lift=0.01)
    s.body_position[:, 5:, 1, 2] += torch.linspace(0, 0.008, 5, device=CUDA)  # one finger moves away again
    x = block()
    out = simulate(x[None], values(1e5), values(0.3), s, CONFIG)["positions"][0]
    skin = (x[:, 0] < 0.012) & (x[:, 2] > 0.018)
    move = s.body_position[0, :, 1] - s.body_position[0, 0, 1]
    for frame in (4, 9):
        torch.testing.assert_close((out[frame] - x)[skin].mean(0), move[frame], atol=2e-4, rtol=0)
    assert (out[9] - x)[x[:, 0] > 0.02, 1].mean() > 0.005  # the rest is pulled along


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
    closing = 0.00125 + torch.linspace(0, 1, 16, device=CUDA).mul(4).clamp(max=1) * 0.00075  # touching from the start, 2.5 mm down to 1 mm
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
    # What touches a finger is held constant in the gradient, while finite differences move it a little.
    assert E.grad.item() == pytest.approx(dE.item(), rel=0.08)
    assert nu.grad.item() == pytest.approx(dn.item(), rel=0.08)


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
    def gradient(length):
        E = values(4e4).requires_grad_()
        out = simulate(block()[None], E, values(0.3), gripped(4), SceneMPMConfig(density=1000.0, segment_substeps=length))
        (out["positions"][:, -1] * 1e3).square().mean().backward()
        return E.grad.item()

    # The GPU adds in another order every time, which alone changes a single gradient by up to 0.07%.
    grads = [sum(gradient(length) for _ in range(8)) / 8 for length in (5, 64)]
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
    assert elastic.quantile(0.9) > 80.0
    assert plastic.max() < 55.0
    torch.testing.assert_close(end(values(5e4), 1e9)["positions"], end(values(5e4), torch.inf)["positions"], rtol=0, atol=1e-6)
    E = values(5e4).requires_grad_()
    # With viscosity: without it a material this weak tears off the fingers, and finite differences scatter.
    flowing = lambda e: simulate(x[None], e, values(0.3), s, FIXED, yield_stress_pa=values(50.0), viscosity_pa_s=values(500.0))
    loss = lambda e: ((flowing(e)["positions"][0, -1] - x)[:, 1] * x[:, 0]).double().mean() * 1e6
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


def test_gradient_with_moving_fingers_matches_finite_differences() -> None:
    s, x = gripped(6, lift=0.01), block()[None]

    def loss(E):
        out = simulate(x, E, values(0.3), s, FIXED)["positions"]
        return ((out[0, -1, :, 1] - x[0, :, 1]).double() * x[0, :, 0].double()).sum() * 1e3

    E = values(3e4).requires_grad_()
    loss(E).backward()
    with torch.no_grad():
        slope = (loss(values(3.06e4)) - loss(values(2.94e4))) / 0.12e4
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


def test_a_body_pulls_no_harder_than_the_material_bears() -> None:
    # A plate slides under a block in free space. Friction of strength k accelerates it by k * area / mass.
    x = block((0.04, 0.02, 0.02))
    s = scene(9, boxes=[(0.2, 0.02, 0.2)], gravity=(0.0, 0.0, 0.0))
    s.body_position[..., 1] = -0.02 + 0.00125  # touches the lowest layer
    s.body_position[:, :, 0, 0] = torch.linspace(0, 0.16, 9, device=CUDA)  # 2 m/s

    def moved(limit):
        return (simulate(x[None], values(1e5), values(0.3), s, CONFIG, yield_stress_pa=values(limit))["positions"][0, -1] - x)[:, 0].mean().item()

    assert moved(torch.inf) > 0.12
    expected = 0.5 * 0.57735 * 200.0 / (1000.0 * 0.02) * 0.08**2  # 18 mm
    assert 0.6 * expected < moved(200.0) < 1.7 * expected  # a cell is a quarter of the height
    assert moved(50.0) < 0.5 * moved(200.0)


def test_captured_substeps_give_the_same_motion(monkeypatch) -> None:
    import joint_training.scene_mpm as module

    x, s = block((0.04, 0.02, 0.02)), gripped(8)
    config = replace(FIXED, substeps_per_frame=41)  # captured ones and a rest
    run = lambda: simulate(x[None], values(1e5), values(0.3), s, config)["positions"]
    captured = run()
    monkeypatch.setattr(module, "GRAPH_SUBSTEPS", 10**6)
    torch.testing.assert_close(captured, run(), atol=2e-5, rtol=0)


def test_skipping_far_parts_changes_nothing(monkeypatch) -> None:
    import joint_training.scene_mpm as module

    # Many small boxes of a hand, some of them turned, squeeze a block from both sides.
    x = block((0.04, 0.02, 0.02))
    boxes = [(0.006, 0.004, 0.005)] * 24
    s = scene(9, boxes=boxes, gravity=(0.0, -9.8, 0.0))
    generator = torch.Generator().manual_seed(0)
    place = torch.rand(24, 3, generator=generator).to(CUDA) * torch.tensor([0.05, 0.0, 0.03], device=CUDA) - torch.tensor([0.025, 0.0, 0.015], device=CUDA)
    side = torch.where(torch.arange(24, device=CUDA) % 2 == 0, 1.0, -1.0)
    s.body_position[0] = x.mean(0) + place
    s.body_position[0, ..., 1] += side * torch.linspace(0.016, 0.011, 9, device=CUDA)[:, None]
    s.body_rotation[0] = torch.linalg.qr(torch.randn(24, 3, 3, generator=generator).to(CUDA)).Q
    run = lambda: simulate(x[None], values(1e5), values(0.3), s, CONFIG)["positions"]
    quick = run()
    assert (quick[0, -1] - x).norm(dim=1).max() > 0.002
    monkeypatch.setattr(module, "part_reach", lambda planes: torch.full(planes.shape[:2], 1e9, device=planes.device))
    torch.testing.assert_close(quick, run(), atol=1.5e-4, rtol=0)  # the same code differs from itself by 5e-5


def test_the_reach_of_a_box_is_its_corner() -> None:
    from joint_training.scene_mpm import TOUCH_M, part_reach

    s = scene(2, boxes=[(0.02, 0.03, 0.06)])
    reach = part_reach(s.body_planes)
    corner = torch.stack([s.body_planes[0, 0, s.body_planes[0, 0, :, a].abs() > 0.5, 3].max() for a in range(3)])
    assert (corner + TOUCH_M).norm().item() <= reach.item() <= 1.02 * (corner + TOUCH_M).norm().item()
    assert part_reach(s.body_planes[:, :, :4]).item() > 1e8  # open on one side


def test_adding_up_in_teams_gives_the_same_motion(monkeypatch) -> None:
    import joint_training.scene_mpm as module

    x = block((0.04, 0.02, 0.02))
    x = torch.cat((x, x[:3] + torch.tensor([0.3, 0.0, 0.1], device=CUDA)))  # and a few far from the rest of their block
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0)).to(CUDA)  # any order goes in and comes out
    x, s = x[order], gripped(8)
    run = lambda: simulate(x[None], values(1e5), values(0.3), s, FIXED)["positions"]
    blocks = run()
    torch.testing.assert_close(blocks[0, 0], x, atol=1e-6, rtol=0)
    step = module._Rollout.step
    monkeypatch.setattr(module._Rollout, "step", lambda self, *args, grouped=False: step(self, *args))
    torch.testing.assert_close(run(), blocks, atol=2e-5, rtol=0)


def test_the_rotation_is_exact_and_never_breaks_down() -> None:
    import warp as wp

    from joint_training.scene_mpm import closest_rotation

    @wp.kernel
    def rotation(F: wp.array(dtype=wp.mat33), out: wp.array(dtype=wp.mat33)):
        out[wp.tid()] = closest_rotation(F[wp.tid()])

    def evaluate(F):
        source, out = (wp.array(values.float().numpy(), dtype=wp.mat33, device=CUDA, requires_grad=True) for values in (F, torch.zeros_like(F)))
        with wp.Tape() as tape:
            wp.launch(rotation, len(F), inputs=[source], outputs=[out], device=CUDA)
        tape.backward(grads={out: wp.array(torch.ones(len(F), 3, 3).cumsum(1).numpy(), dtype=wp.mat33, device=CUDA)})
        return torch.from_numpy(out.numpy()), torch.from_numpy(source.grad.numpy())

    generator = torch.Generator().manual_seed(0)
    random = lambda: torch.randn(3000, 3, 3, generator=generator, dtype=torch.double)
    turn, axes = torch.linalg.qr(random()).Q, torch.linalg.qr(random()).Q
    turn = turn * torch.linalg.det(turn)[:, None, None].sign()
    strain = torch.tensor([0.02, 0.2, 0.6], dtype=torch.double).repeat(1000)[:, None]
    stretch = torch.exp(torch.randn(3000, 3, generator=generator, dtype=torch.double) * strain)
    found, slope = evaluate(turn @ axes @ torch.diag_embed(stretch) @ axes.mT)
    torch.testing.assert_close(found, turn.float(), atol=2e-6, rtol=0)  # known exactly, not taken from another solver
    assert slope.isfinite().all()

    broken = [torch.zeros(3, 3), torch.diag(torch.tensor([1.0, 1.0, 0.0])), torch.diag(torch.tensor([1.0, 1.0, -0.2])), 1e-4 * torch.eye(3)]
    assert all(values.isfinite().all() for values in evaluate(torch.stack(broken)))


def test_undeformed_material_that_can_yield_has_a_gradient() -> None:
    x = block()
    E = values(5e4).requires_grad_()
    simulate(x[None], E, values(0.3), gripped(3), FIXED, yield_stress_pa=values(1e3))["positions"].sum().backward()
    assert E.grad.isfinite().all()


def test_one_stiffness_for_all_particles_equals_one_for_the_scene():
    x = block()[None]
    whole = simulate(x, values(4e4), values(0.3), gripped(4), CONFIG)["positions"]
    each = simulate(x, torch.full(x.shape[:2], 4e4, device=CUDA), values(0.3), gripped(4), CONFIG)["positions"]
    assert (whole - each).abs().max() < 1e-5


def test_stiffness_of_single_particles_has_the_right_gradient():
    x = block()[None]
    E = (4e4 * (1 + 0.5 * torch.sin(x[..., 0] * 150))).requires_grad_()
    along = torch.cos(x[..., 0] * 90 + x[..., 1] * 60)
    loss_of(E, x=x).backward()
    with torch.no_grad():
        numeric = (loss_of(E * (1 + 0.02 * along), x=x) - loss_of(E * (1 - 0.02 * along), x=x)) / 0.04
    assert (E.grad * E * along).sum().item() == pytest.approx(numeric.item(), rel=0.08)


def test_an_object_that_already_moves_keeps_moving():
    x = block()[None]
    speed = values(0.2, 0.0, -0.1)
    out = simulate(x, values(1e5), values(0.3), scene(6, gravity=(0.0, 0.0, 0.0)), CONFIG, velocity=speed.expand_as(x))["positions"]
    assert (out[0, -1] - x[0] - 0.05 * speed).abs().max() < 2e-5


def test_nu_of_single_particles_has_the_right_gradient_and_matches_one_for_the_scene():
    x = block()[None]
    with torch.no_grad():
        whole = simulate(x, values(4e4), values(0.3), gripped(4), CONFIG)["positions"]
        each = simulate(x, values(4e4), torch.full(x.shape[:2], 0.3, device=CUDA), gripped(4), CONFIG)["positions"]
    assert (whole - each).abs().max() < 1e-5
    nu = (0.3 + 0.08 * torch.sin(x[..., 0] * 150)).requires_grad_()
    along = 0.01 * torch.cos(x[..., 0] * 90 + x[..., 1] * 60)
    loss_of(values(4e4), x=x, nu=nu).backward()
    with torch.no_grad():
        numeric = (loss_of(values(4e4), x=x, nu=nu + along) - loss_of(values(4e4), x=x, nu=nu - along)) / 2
    assert (nu.grad * along).sum().item() == pytest.approx(numeric.item(), rel=0.08)


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_density_and_yield_stress_may_differ_from_particle_to_particle(total_lagrangian) -> None:
    s, x = gripped(6), block()
    config = SceneMPMConfig(density=1000.0, segment_substeps=8, substeps_per_frame=60, total_lagrangian=total_lagrangian, self_contact=False)
    flow = dict(E_pa=values(5e4), nu=values(0.3), scene=s, config=config)
    each = lambda value: torch.full((1, len(x)), float(value), device=CUDA)
    whole = simulate(x[None], **flow, yield_stress_pa=values(800.0), density=values(900.0))["positions"]
    same = simulate(x[None], **flow, yield_stress_pa=each(800.0), density=each(900.0))["positions"]
    torch.testing.assert_close(same, whole, rtol=0, atol=1e-6)

    # Random patterns, and the change along one direction of each against differences.
    draw = torch.Generator().manual_seed(0)
    noise = lambda *shape: torch.randn(*shape, generator=draw).to(CUDA)
    weigh = noise(*whole.shape)
    log = {"yield_stress_pa": each(800.0).log() + 0.2 * noise(1, len(x)), "density": each(900.0).log() + 0.2 * noise(1, len(x))}
    loss = lambda logs: (simulate(x[None], **flow, **{key: value.exp() for key, value in logs.items()})["positions"] * weigh).double().sum()
    for name in log:
        leaf = {key: value.clone().requires_grad_() for key, value in log.items()}
        loss(leaf).backward()
        slope = leaf[name].grad
        assert slope.abs().max() > 0
        along = slope / slope.norm()
        size = 0.03 * len(x) ** 0.5 / 4
        ends = [loss({**log, name: log[name] + sign * size * along}) for sign in (1, -1)]
        assert float((ends[0] - ends[1]) / (2 * size)) == pytest.approx(float(slope.norm()), rel=0.1), name


def stacked(gap=0.0):
    """A block on the floor and another on it, ``gap`` above, and the number of the object of each particle."""
    lower, upper = block((0.03, 0.02, 0.02)), block((0.02, 0.02, 0.02), low=(0.005, 0.02 + gap, 0.0))
    return torch.cat((lower, upper)), (torch.arange(len(lower) + len(upper), device=CUDA) >= len(lower)).long()


def pinched(frames, lift):
    """Two fingers hold the upper of the ``stacked`` blocks and move up."""
    s = scene(frames, boxes=[(0.006, 0.006, FINGER)] * 2, floor=0.0, interval=1 / 30)
    for index, (z, n) in enumerate(((0.00125, 1.0), (0.01875, -1.0))):
        s.body_position[:, :, index] = torch.tensor([0.015, 0.032, z - n * FINGER], device=CUDA)
        s.body_position[:, :, index, 1] += torch.linspace(0, lift, frames, device=CUDA)
    return s


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_objects_that_only_touch_come_apart(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=total_lagrangian, measured_step=total_lagrangian)
    x, objects = stacked()
    s = pinched(7, 0.012)
    rise = lambda **told: (lambda y: [float((y[-1] - y[0])[objects == k, 1].mean()) for k in (0, 1)])(
        simulate(x[None], values(1e5), values(0.3), s, config, **told)["positions"][0])
    assert min(rise()) > 0.0115, "without objects what shares nodes moves together"
    assert rise(objects=torch.full_like(objects, 7)[None]) == pytest.approx(rise(), abs=1e-6)
    lower, upper = rise(objects=objects[None])
    assert upper > 0.0115 and abs(lower) < 0.001


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_an_object_lands_on_another_and_stays_there(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=total_lagrangian, measured_step=total_lagrangian)
    x, objects = stacked(gap=0.004)
    y = simulate(x[None], values(1e5), values(0.3), scene(16, floor=0.0, interval=1 / 30), config, objects=objects[None])["positions"][0]
    fallen = (y[0] - y[:])[:, objects == 1, 1].mean(1)
    assert 0.003 < fallen[-1] < 0.006 and (fallen[10:] - fallen[-1]).abs().max() < 0.0005


def test_scenes_with_different_numbers_of_objects_do_not_affect_each_other() -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=True, measured_step=True)
    x, objects = stacked()
    there = torch.stack((torch.ones_like(objects).bool(), objects == 0, torch.ones_like(objects).bool()))
    told = torch.stack((objects * 5 + 3, objects, torch.zeros_like(objects)))
    s = Scene(**{key: getattr(pinched(4, 0.006), key).repeat_interleave(3, 0) for key in Scene.KEYS})
    both = simulate(x.expand(3, -1, -1), values(1e5, 4e4, 1e5), values(0.3, 0.3, 0.3), s, config, active=there, objects=told)
    for k, E in enumerate((1e5, 4e4, 1e5)):
        alone = simulate(x[None], values(E), values(0.3), pinched(4, 0.006), config, active=there[k:k + 1], objects=told[k:k + 1])
        torch.testing.assert_close(both["positions"][k][:, there[k]], alone["positions"][0][:, there[k]], atol=2e-6, rtol=0)
        torch.testing.assert_close(both["deformation"][k][:, there[k]], alone["deformation"][0][:, there[k]], atol=2e-4, rtol=0)
    with pytest.raises(ValueError, match="above the limit"):
        simulate(x[None], values(1e5), values(0.3), pinched(4, 0.006), replace(config, max_objects=1), objects=objects[None])


def test_the_gradient_passes_from_one_object_to_another() -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, substeps_per_frame=60, segment_substeps=20)
    x, objects = stacked(gap=0.001)

    def loss(E):  # of the lower block, by where the upper one ends
        y = simulate(x[None], torch.where(objects == 0, E, 8e4)[None], values(0.3), scene(5, floor=0.0), config, objects=objects[None])["positions"]
        return y[0, -1, objects == 1, 1].mean() * 1e3

    E = torch.tensor(4e4, device=CUDA, requires_grad=True)
    loss(E).backward()
    with torch.no_grad():
        difference = (loss(E + 400) - loss(E - 400)) / 800
    assert E.grad != 0 and float(E.grad) == pytest.approx(float(difference), rel=0.05)


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_what_lies_on_another_object_neither_sinks_nor_creeps(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=total_lagrangian, measured_step=total_lagrangian)
    lower, upper = block((0.05, 0.02, 0.05)), block((0.02, 0.02, 0.02), low=(0.01625, 0.02, 0.01625))  # not in line with its particles
    x = torch.cat((lower, upper))
    objects = (torch.arange(len(x), device=CUDA) >= len(lower)).long()
    for sideways, most in ((0.0, 0.0005), (0.15 * 9.8, 0.002)):  # of a friction of 0.3; without its memory it creeps 6 to 13 mm
        s = scene(13, floor=0.0, interval=1 / 30, gravity=(sideways, -9.8, 0.0))
        y = simulate(x[None], values(1e5), values(0.3), s, config, objects=objects[None])["positions"][0]
        moved = (y[-1] - y[0])[objects == 1].mean(0) - (y[-1] - y[0])[objects == 0].mean(0)
        assert moved.abs().max() < most


def stuck(pascal):
    """The strength of the bond between the objects 0 and 1."""
    return torch.as_tensor(pascal, device=CUDA).float() * (1 - torch.eye(2, device=CUDA))[None]


def torn(frames, lift):
    """Fingers hold the lower end of one block and the upper end of another on top of it, which they pull up."""
    s = scene(frames, boxes=[(0.012, 0.005, FINGER)] * 4, gravity=(0.0, 0.0, 0.0), interval=1 / 30)
    for index, (y, z, n) in enumerate(((0.005, 0.00125, 1.0), (0.005, 0.01875, -1.0), (0.055, 0.00125, 1.0), (0.055, 0.01875, -1.0))):
        s.body_position[:, :, index] = torch.tensor([0.01, y, z - n * FINGER], device=CUDA)
        if index > 1:
            s.body_position[:, :, index, 1] += torch.linspace(0, lift, frames, device=CUDA)
    return s


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_a_bond_holds_up_to_its_strength_and_then_lets_go_for_good(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=total_lagrangian, measured_step=total_lagrangian)
    x = torch.cat((block((0.02, 0.03, 0.02)), block((0.02, 0.03, 0.02), low=(0.0, 0.03, 0.0))))
    objects = (x[:, 1] > 0.03).long()
    run = lambda s, **told: simulate(x[None], values(1e5), values(0.3), s, config, **told)["positions"][0]
    whole = run(torn(7, 0.006))
    torch.testing.assert_close(run(torn(7, 0.006), objects=objects[None], bond_pa=stuck(1e6)), whole, atol=3e-4, rtol=0)
    # It is pulled apart beyond its 10 kPa, pushed together again, and does not stick any more.
    s = torn(19, 0.0)
    way = torch.cat((torch.linspace(0, 0.008, 7), torch.linspace(0.008, 0, 7)[1:], torch.linspace(0, 0.008, 7)[1:])).to(CUDA)
    s.body_position[:, :, 2:, 1] += way[None, :, None]
    y = run(s, objects=objects[None], bond_pa=stuck(1e4))
    gap = y[:, objects == 1, 1].amin(1) - y[:, objects == 0, 1].amax(1)
    assert gap[6] > 0.009 and gap[12] < 0.004 and gap[18] > 0.009


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_a_bond_carries_the_weight_that_hangs_from_it(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=total_lagrangian, measured_step=total_lagrangian)
    x, objects = stacked()  # the lower block weighs 147 Pa on the 4 cm2 between the two
    rise = lambda pascal: (lambda y: float((y[-1] - y[0])[objects == 0, 1].mean()))(
        simulate(x[None], values(1e5), values(0.3), pinched(7, 0.012), config, objects=objects[None], bond_pa=stuck(pascal))["positions"][0])
    assert rise(2e3) > 0.0118 and abs(rise(100.0)) < 0.001


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_the_gradient_passes_through_a_bond(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, substeps_per_frame=90, segment_substeps=30, total_lagrangian=total_lagrangian)
    x = torch.cat((block((0.02, 0.03, 0.02)), block((0.02, 0.03, 0.02), low=(0.0, 0.03, 0.0))))
    objects = (x[:, 1] > 0.03).long()

    def loss(E, pascal):  # E of the upper block
        y = simulate(x[None], torch.where(objects == 1, E, 1e5)[None], values(0.3), torn(3, 0.002), config, objects=objects[None], bond_pa=stuck(1.0) * pascal)["positions"][0]
        return (y[1:, objects == 1, 1].mean() + 2 * y[1:, objects == 0, 1].mean()) * 1e3

    def slopes(pascal):
        E, pascal = torch.tensor(8e4, device=CUDA, requires_grad=True), torch.tensor(pascal, device=CUDA, requires_grad=True)
        loss(E, pascal).backward()
        with torch.no_grad():
            return float(E.grad), float((loss(E * 1.02, pascal) - loss(E * 0.98, pascal)) / (0.04 * E)), float(pascal.grad), float((loss(E, pascal * 1.005) - loss(E, pascal * 0.995)) / (0.01 * pascal))

    of_E, difference, of_bond, _ = slopes(2e5)
    assert of_E == pytest.approx(difference, rel=0.03) and of_bond == 0  # what holds does not depend on how well
    if total_lagrangian:  # it breaks; the other solver is too rough there for a difference
        *_, of_bond, difference = slopes(1e4)
        assert of_bond == pytest.approx(difference, rel=0.1)


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_an_object_that_is_held_stands_still_and_carries_others(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=total_lagrangian, measured_step=total_lagrangian)
    x, objects = stacked()
    run = lambda s, hold, **told: simulate(x[None], values(1e5), values(0.3), s, config, objects=objects[None], hold_s2=values(hold, 0.0)[None], **told)["positions"][0]
    alone = scene(10, interval=1 / 30)  # without a floor
    still = lambda y: (y[:, objects == 0] - y[0, objects == 0]).norm(dim=-1).max()
    y = run(alone, 1e10)
    assert still(y) < 1e-4 and (y[-1] - y[0])[objects == 1].norm(dim=-1).max() < 1e-3
    y = run(alone, 0.0)
    torch.testing.assert_close((y[-1] - y[0])[..., 1].mean(), torch.tensor(-0.5 * 9.8 * 0.3**2, device=CUDA), rtol=0.03, atol=0)
    lifted = pinched(7, 0.012)
    lifted.plane_normal.zero_()
    for told in ({}, {"bond_pa": stuck(1e3)}, {"bond_pa": stuck(2e5)}):
        assert still(run(lifted, 1e10, **told)) < 2e-4


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_how_firmly_an_object_is_held_has_the_right_gradient(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, substeps_per_frame=60, segment_substeps=20, total_lagrangian=total_lagrangian)
    x, objects = stacked()

    def loss(hold):
        told = torch.stack((hold, 0 * hold))[None]
        return simulate(x[None], values(1e5), values(0.3), scene(7, interval=1 / 30), config, objects=objects[None], hold_s2=told)["positions"][0, 1:, :, 1].mean() * 1e3

    hold = torch.tensor(1e3, device=CUDA, requires_grad=True)
    loss(hold).backward()
    with torch.no_grad():
        difference = (loss(hold * 1.05) - loss(hold * 0.95)) / 100
    assert float(hold.grad) == pytest.approx(float(difference), rel=0.03)


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_shares_of_objects_mean_what_their_numbers_do(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=total_lagrangian, measured_step=total_lagrangian)
    x, objects = stacked()
    places = torch.eye(5, device=CUDA)
    run = lambda s, **told: simulate(x[None], values(1e5), values(0.3), s, config, **told)["positions"][0]
    air = pinched(7, 0.012)
    air.plane_normal.zero_()
    spread = torch.where(objects[:, None] == 1, 0.5 * places[1] + 0.3 * places[3] + 0.2 * places[4], places[0])
    for s, hold in ((pinched(7, 0.012), values(0.0, 0.0, 0.0, 0.0, 0.0)), (air, values(1e10, 0.0, 0.0, 0.0, 0.0))):
        numbered = run(s, objects=objects[None], hold_s2=hold[None])
        for share in (places[objects], spread):  # an object that lies evenly in several places is one all the same
            torch.testing.assert_close(run(s, share=share[None], hold_s2=hold[None]), numbered, atol=1e-5, rtol=0)
    # A small share in something that stands still does not hold the other one back.
    y = run(air, share=(0.97 * places[objects] + 0.03 * places[1 - objects])[None], hold_s2=values(1e10, 0.0, 0.0, 0.0, 0.0)[None])
    assert (y[-1] - y[0])[objects == 1, 1].mean() > 0.011 and (y[-1] - y[0])[objects == 0].abs().max() < 1e-3


def test_lifting_tells_apart_what_was_taken_for_one_object() -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, substeps_per_frame=70, segment_substeps=35, total_lagrangian=True)
    x, objects = stacked()
    s = pinched(5, 0.012)
    with torch.no_grad():
        truth = simulate(x[None], values(1e5), values(0.3), s, config, objects=objects[None])["positions"]
    apart = torch.cdist(x, x)
    around = torch.exp(-(apart / 0.005) ** 2)  # near particles learn together, as they would from a picture
    around = around / around.sum(1, keepdim=True)
    one, two = ((apart < 0.0036) & (apart > 0)).nonzero(as_tuple=True)
    learned = torch.zeros(len(x), 4, device=CUDA, requires_grad=True)
    descent, misses = torch.optim.Adam([learned], lr=0.3), []
    for _ in range(90):
        share = (values(3.6, 0.0, 0.0, 0.3) + around @ learned).softmax(-1)
        miss = ((simulate(x[None], values(1e5), values(0.3), s, config, share=share[None])["positions"] - truth) * 1e3).square().sum(-1).mean()
        unit = torch.nn.functional.normalize(share, dim=-1)
        descent.zero_grad()
        (miss + (1 - (unit[one] * unit[two]).sum(-1)).mean()).backward()
        assert learned.grad.isfinite().all()
        descent.step()
        misses.append(float(miss.detach()))
    assert misses[-1] < 0.01 * misses[0]
    main, border = share.argmax(-1), objects[one] != objects[two]
    cut = main[one] != main[two]
    assert cut[border].float().mean() > 0.98 and cut[~border].float().mean() < 0.02


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_a_finger_moves_all_of_an_object_that_lies_a_little_in_an_empty_place(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=total_lagrangian, measured_step=total_lagrangian)
    x, objects = stacked()
    places = torch.eye(4, device=CUDA)
    run = lambda **told: simulate(x[None], values(1e5), values(0.3), pinched(7, 0.012), config, **told)["positions"][0]
    share = 0.9 * places[objects] + 0.1 * torch.where(objects[:, None] == 0, places[2], places[3])
    torch.testing.assert_close(run(share=share[None]), run(objects=objects[None]), atol=1e-5, rtol=0)
    # Where others own the object, it does not take them along.
    y = run(share=(0.97 * places[objects] + 0.03 * torch.where(objects[:, None] == 0, places[2], places[0]))[None])
    assert (y[-1] - y[0])[objects == 1, 1].mean() > 0.0115 and (y[-1] - y[0])[objects == 0, 1].mean() < 5e-4


@pytest.mark.parametrize("total_lagrangian", [False, True])
def test_still_points_do_what_an_object_that_is_held_does(total_lagrangian) -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=total_lagrangian, measured_step=total_lagrangian)
    table, lying = block((0.2, 0.005, 0.2), low=(-0.09, -0.005, -0.09)), block((0.02, 0.02, 0.02), low=(0.0004, 0.002, 0.0007))  # much wider than the grid
    x = torch.cat((table, lying))
    objects = (torch.arange(len(x), device=CUDA) >= len(table)).long()
    top = table[table[:, 1] > -0.0025]
    up = torch.zeros_like(top)
    up[:, 1] = 1
    there = lambda points: torch.ones(1, len(points), dtype=torch.bool, device=CUDA)
    for sideways in (0.0, 0.15 * 9.8):
        s = scene(10, floor=-0.05, interval=1 / 30, gravity=(sideways, -9.8, 0.0))
        held = simulate(x[None], values(1e5), values(0.3), s, config, objects=objects[None], hold_s2=values(1e10, 0.0)[None])["positions"][0][:, objects == 1]
        # With a normal that is given and not found, it comes to lie up to a quarter of a particle beside that.
        for still, aside in ((Still(table[None], there(table), 0.0025), 3e-4), (Still(top[None], there(top), 0.0025, up[None]), 7e-4)):
            y = simulate(lying[None], values(1e5), values(0.3), s, config, still=still)["positions"][0]
            assert (y - held).norm(dim=-1).mean(1).max() < aside
            assert 0.0015 < (y[0] - y[-1])[:, 1].mean() < 0.0025 and (y[-1] - y[-2]).norm(dim=-1).max() < 2e-4


def test_still_points_of_one_scene_mean_nothing_to_another() -> None:
    config = SceneMPMConfig(dx=0.01, density=500.0, cfl=0.45, total_lagrangian=True, measured_step=True)
    table, lying = block((0.06, 0.005, 0.06), low=(-0.02, -0.005, -0.02)), block((0.02, 0.02, 0.02))
    there = torch.stack((torch.ones(len(table), dtype=torch.bool, device=CUDA), torch.zeros(len(table), dtype=torch.bool, device=CUDA)))
    y = simulate(lying.expand(2, -1, -1), values(1e5, 1e5), values(0.3, 0.3), scene(7, batch=2, interval=1 / 30), config, still=Still(table.expand(2, -1, -1), there, 0.0025))["positions"]
    fallen = (y[:, 0] - y[:, -1])[..., 1].mean(1)
    assert fallen[0].abs() < 1e-3 and fallen[1] > 0.15
