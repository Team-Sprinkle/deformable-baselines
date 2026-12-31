"""The total Lagrangian mode of the simulator."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("warp")
if not torch.cuda.is_available():
    pytest.skip("Scene MPM tests need CUDA", allow_module_level=True)

from joint_training.scene_mpm import simulate
from test_scene_mpm import CONFIG, CUDA, FINGER, FIXED, block, gripped, scene, values

HERE = replace(CONFIG, total_lagrangian=True)
STEADY = replace(FIXED, total_lagrangian=True)


def test_it_starts_like_the_usual_solver():
    x, s = block()[None], gripped(2, floor=0.0)
    one = replace(FIXED, substeps_per_frame=1)
    usual = simulate(x, values(2e4), values(0.3), s, one)
    here = simulate(x, values(2e4), values(0.3), s, replace(one, total_lagrangian=True))
    torch.testing.assert_close(here["positions"], usual["positions"], atol=2e-7, rtol=0)
    torch.testing.assert_close(here["deformation"], usual["deformation"], atol=2e-4, rtol=0)


def test_small_motion_is_that_of_the_usual_solver():
    x, s = block()[None], gripped(6, lift=0.002)
    usual = simulate(x, values(1e5), values(0.3), s, FIXED)["positions"]
    here = simulate(x, values(1e5), values(0.3), s, STEADY)["positions"]
    assert (here - usual).norm(dim=-1).max() < 3e-4


def test_a_turn_makes_no_stress():
    x = block()[None]
    s = scene(11, gravity=(0.0, 0.0, 0.0))
    middle, spin = x.mean(1, keepdim=True), values(0.0, 0.0, 15.0)
    out = simulate(x, values(2e4), values(0.3), s, HERE, velocity=torch.linalg.cross(spin.expand_as(x), x - middle))
    size = torch.linalg.svdvals(out["deformation"][0, -1])
    assert (size - 1).abs().max() < 0.05
    moved = out["positions"][0, -1] - out["positions"][0, -1].mean(0)
    torch.testing.assert_close(moved.norm(dim=-1), (x - middle)[0].norm(dim=-1), atol=5e-4, rtol=0)


def test_a_bar_that_the_usual_solver_tears_stays_in_one_piece():
    x = block(size=(0.04, 0.015, 0.015))
    s = gripped(40, lift=0.0, faces=(0.0, 0.015), gravity=(0.0, 0.0, 0.0))
    s = replace(s, body_rotation=s.body_rotation.repeat(1, 1, 2, 1, 1), body_position=s.body_position.repeat(1, 1, 2, 1), body_planes=s.body_planes.repeat(1, 2, 1, 1))
    s.body_position[:, :, 2:, 0] = 0.035 + torch.linspace(0, 0.06, 40, device=CUDA)[:, None]
    gap = {}
    for name, config in (("usual", CONFIG), ("here", HERE)):
        at = simulate(x[None], values(3e4), values(0.3), s, config)["positions"][0, -1, :, 0].sort().values
        assert at[-1] - at[0] > 0.08
        gap[name] = float((at[1:] - at[:-1]).max())
    assert gap["usual"] > 0.04 and gap["here"] < 0.025


def test_parts_that_meet_later_do_not_become_one():
    lower, upper = block(size=(0.02, 0.01, 0.02)), block(size=(0.02, 0.01, 0.02), low=(0.0, 0.045, 0.0))
    x = torch.cat((lower, upper))[None]
    start = torch.zeros_like(x)
    start[:, :len(lower), 1], start[:, len(lower):, 1] = 0.35, -0.35  # they pass each other within 0.1 s
    s = scene(16, gravity=(0.0, 0.0, 0.0))
    out = simulate(x, values(5e4), values(0.3), s, replace(HERE, self_contact=False), velocity=start)["positions"][0, -1]
    move = (out - x[0])[:, 1]
    torch.testing.assert_close(move[:len(lower)].mean(), values(0.0525)[0], atol=1e-3, rtol=0)
    torch.testing.assert_close(move[len(lower):].mean(), values(-0.0525)[0], atol=1e-3, rtol=0)


def test_the_floor_stops_it_where_it_is_now():
    x = block(low=(0, 0.002, 0))
    out = simulate(x[None], values(5e4), values(0.3), scene(30, floor=0.0), HERE)["positions"]
    assert out[0, -1, :, 1].min() > -0.006
    assert out[0, -1, :, 1].max() < 0.03


def loss(x, E, nu, **material):
    # Not on a floor when it flows: which nodes are below the floor then changes with E, and finite differences scatter.
    out = simulate(x, E, nu, gripped(4, floor=None if material else 0.0), STEADY, **material)
    target = out["positions"][:, 0].detach() + values(0.0, 0.002, 0.0)
    weight = 1 + torch.arange(x.shape[1], device=CUDA) / x.shape[1]
    return (((out["positions"][:, 1:] - target[:, None]) * 1e3).square().sum(-1) * weight).mean() + 10 * out["deformation"][:, -1, :, 0, 1].mean()


@pytest.mark.parametrize("flows", [False, True])
def test_material_gradients_match_finite_differences(flows):
    x, material = block()[None], {"yield_stress_pa": values(150.0), "viscosity_pa_s": values(5.0)} if flows else {}
    E, nu = values(4e4).requires_grad_(), values(0.3).requires_grad_()
    loss(x, E, nu, **material).backward()
    with torch.no_grad():
        dE = (loss(x, values(4.08e4), values(0.3), **material) - loss(x, values(3.92e4), values(0.3), **material)) / 1.6e3
        dn = (loss(x, values(4e4), values(0.306), **material) - loss(x, values(4e4), values(0.294), **material)) / 0.012
    assert E.grad.item() == pytest.approx(dE.item(), rel=0.08)
    assert nu.grad.item() == pytest.approx(dn.item(), rel=0.08)


def test_position_gradient_matches_a_finite_difference():
    x = block()[None]
    direction = torch.zeros_like(x)
    direction[..., 1] = torch.sin(200 * x[..., 0]) * (x[..., 0] > 0.018)  # away from the fingers
    s = gripped(4, gravity=(0.0, 0.0, 0.0))

    def total(at):
        out = simulate(at, values(4e4), values(0.3), s, STEADY)["positions"]
        return ((out[:, -1] - x) * 1e3).square().sum(-1).mean()

    moved = x.clone().requires_grad_()
    total(moved).backward()
    with torch.no_grad():
        slope = (total(x + 5e-5 * direction) - total(x - 5e-5 * direction)) / 1e-4
    assert (moved.grad * direction).sum().item() == pytest.approx(slope.item(), rel=0.1)


TOUCHING = replace(HERE, self_contact=True)


def two_blocks(speed=0.35, gap=0.035):
    lower, upper = block(size=(0.02, 0.01, 0.02)), block(size=(0.02, 0.01, 0.02), low=(0.0, 0.01 + gap, 0.0))
    start = torch.zeros(1, len(lower) + len(upper), 3, device=CUDA)
    start[:, :len(lower), 1], start[:, len(lower):, 1] = speed, -speed
    return torch.cat((lower, upper))[None], start, len(lower)


def test_parts_that_meet_push_each_other_and_come_apart_again():
    x, start, half = two_blocks()
    s = scene(16, gravity=(0.0, 0.0, 0.0))
    out = simulate(x, values(5e4), values(0.3), s, TOUCHING, velocity=start)["positions"][0]
    gap = out[:, half:, 1].amin(1) - out[:, :half, 1].amax(1)
    assert gap.min() > 0.0005  # never into each other
    assert (out[:, half:].mean(1) - out[:, :half].mean(1))[:, 1].min() > 0.009
    torch.testing.assert_close(out[-1].mean(0), x[0].mean(0), atol=1e-4, rtol=0)  # what one gets the other loses
    apart = simulate(x, values(5e4), values(0.3), s, HERE, velocity=start)["positions"][0]
    torch.testing.assert_close(out[3], apart[3], atol=1e-6, rtol=0)  # before they meet nothing differs


def test_parts_that_never_meet_are_left_alone():
    x, s = block()[None], gripped(6, floor=0.0)
    plain = simulate(x, values(5e4), values(0.3), s, HERE)["positions"]
    torch.testing.assert_close(simulate(x, values(5e4), values(0.3), s, TOUCHING)["positions"], plain, atol=2e-6, rtol=0)


def test_scenes_do_not_meet_each_other():
    x, start, _ = two_blocks()
    s = scene(16, gravity=(0.0, 0.0, 0.0))
    alone = simulate(x, values(5e4), values(0.3), s, TOUCHING, velocity=start)["positions"][0]
    both = simulate(torch.cat((x, x)), values(5e4, 5e4), values(0.3, 0.3), scene(16, batch=2, gravity=(0.0, 0.0, 0.0)), TOUCHING, velocity=torch.cat((start, 0 * start)))["positions"]
    torch.testing.assert_close(both[0], alone, atol=1e-4, rtol=0)
    torch.testing.assert_close(both[1, -1], x[0], atol=1e-6, rtol=0)


def test_the_gradient_holds_while_parts_push_each_other():
    x, start, half = two_blocks(speed=1.0, gap=0.025)
    s, config = scene(3, gravity=(0.0, 0.0, 0.0)), replace(TOUCHING, substeps_per_frame=100)

    def between(E):
        out = simulate(x, E, values(0.3), s, config, velocity=start)["positions"][0, -1]
        return (out[half:, 1].double().mean() - out[:half, 1].double().mean()) * 1e3

    E = values(5e4).requires_grad_()
    between(E).backward()
    with torch.no_grad():
        slope = [float(between(values(5e4 + h)) - between(values(5e4 - h))) / (2 * h) for h in (500.0, 1000.0, 2000.0)]
    with torch.no_grad():
        apart = simulate(x, values(5e4), values(0.3), s, replace(config, self_contact=False), velocity=start)["positions"][0, -1]
        touching = simulate(x, values(5e4), values(0.3), s, config, velocity=start)["positions"][0, -1]
    assert (apart - touching).norm(dim=-1).mean() > 1e-3  # they do meet
    print(E.grad.item(), slope)
    assert E.grad.item() == pytest.approx(slope[1], rel=0.15)


PUSHED = replace(HERE, body_contact="push")


def test_friction_holds_what_two_fingers_lift():
    x, s = block(), gripped(30, lift=0.03)
    move = (simulate(x[None], values(1e5), values(0.3), s, PUSHED)["positions"][0, -1] - x)[:, 1]
    skin = (x[:, 0] < 0.012) & ((x[:, 2] > 0.018) | (x[:, 2] < 0.002))
    assert move[skin].mean().item() == pytest.approx(0.03, abs=0.002)
    loose = (simulate(x[None], values(1e5), values(0.3), s, replace(PUSHED, body_friction=0.0))["positions"][0, -1] - x)[:, 1]
    assert loose[skin].mean() < 0.0  # without friction it falls


def closing(frames, gap):
    """Two fingers close on a sheet 1 cm thick until only ``gap`` is left, which is less than it can be pressed to."""
    s = gripped(frames, lift=0.0, faces=(0.0, 0.01), gravity=(0.0, 0.0, 0.0))
    way = torch.linspace(0, (0.0075 - gap) / 2, frames, device=CUDA)
    s.body_position[:, :, 0, 2] += way
    s.body_position[:, :, 1, 2] -= way
    return s


def test_closing_fingers_do_not_crush_the_material():
    x = block(size=(0.03, 0.02, 0.01))
    volume = {config.body_contact: torch.linalg.det(simulate(x[None], values(3e4), values(0.3), closing(30, 0.001), config)["deformation"][0, -1]).amin().item() for config in (HERE, PUSHED)}
    assert volume["follow"] < 0.3 and volume["push"] > 0.6


def test_the_gradient_holds_while_fingers_push():
    # Few substeps: over many, particles that touch and leave again make the motion itself jump with E.
    x, s = block()[None], gripped(2, lift=0.002, interval=0.0005)
    config = replace(STEADY, body_contact="push", substeps_per_frame=3)

    def lifted(E):
        return ((simulate(x, E, values(0.3), s, config)["positions"][0, -1] - x[0])[:, 1] * x[0, :, 0]).double().mean() * 1e6

    E = values(4e4).requires_grad_()
    lifted(E).backward()
    with torch.no_grad():
        slope = [float(lifted(values(4e4 + h)) - lifted(values(4e4 - h))) / (2 * h) for h in (400.0, 1600.0)]
    assert E.grad.item() == pytest.approx(slope[1], rel=0.05)


def test_a_particle_touches_with_its_surface():
    def lift(gap, config):
        x, s = block(), gripped(10, lift=0.01, faces=(-gap, 0.02 + gap), gravity=(0.0, 0.0, 0.0))
        return (simulate(x[None], values(1e5), values(0.3), s, config)["positions"][0, -1] - x)[x[:, 0] < 0.01, 1].mean().item()

    assert lift(0.001, HERE) == pytest.approx(0.01, abs=0.002) and abs(lift(0.001, CONFIG)) < 1e-4
    assert abs(lift(0.002, HERE)) < 1e-4  # farther than the radius of 1.25 mm


@pytest.mark.parametrize("config", [CONFIG, HERE], ids=["usual", "here"])
def test_a_scene_moves_the_same_whatever_it_is_batched_with(config):
    x, one = block(), gripped(12, lift=0.02)
    three = type(one)(**{key: getattr(one, key).repeat(3, *[1] * (getattr(one, key).ndim - 1)) for key in one.KEYS})
    stiffness = values(3e3, 1e5, 2e6)  # needs 1, 6 and 26 times as many substeps
    how = replace(config, substeps_per_frame=None)

    def run(E, scenes):
        E = E.clone().requires_grad_()
        out = simulate(x.expand(len(E), -1, -1), E, E.detach() * 0 + 0.3, scenes, how)["positions"]
        ((out[:, -1] - x)[..., 1] * x[:, 0]).double().sum().mul(1e6).backward()
        return out.detach(), E.grad

    together, slope = run(stiffness, three)
    for index in range(3):
        alone, of_alone = run(stiffness[index:index + 1], one)
        assert (together[index] - alone[0]).norm(dim=-1).max() < 2e-5
        assert slope[index].item() == pytest.approx(of_alone.item(), rel=0.02)


MEASURED = replace(HERE, measured_step=True)


def test_measured_steps_are_fewer_and_change_little():
    x, s = block()[None], gripped(6, lift=0.002)
    usual = simulate(x, values(1e5), values(0.3), s, replace(HERE, cfl=0.45))
    here = simulate(x, values(1e5), values(0.3), s, MEASURED)
    assert here["substeps"].max() < 0.7 * usual["substeps"].max()
    assert (here["positions"] - usual["positions"]).norm(dim=-1).max() < 3e-4


@pytest.mark.parametrize("nu", [0.0, 0.3, 0.45])
def test_measured_steps_are_close_to_the_longest_that_stay_calm(nu):
    x, s = block()[None], gripped(20, lift=0.004)
    here = simulate(x, values(1e5), values(nu), s, MEASURED)
    size = lambda at: float((at - at.mean(0)).norm(dim=-1).max())
    whole = lambda out: 0.7 < size(out["positions"][0, -1]) / size(x[0]) < 1.3
    assert whole(here)
    longer = replace(HERE, substeps_per_frame=int(here["substeps"].min() * 0.53))  # 1.4 times the step at which it should blow up
    assert not whole(simulate(x, values(1e5), values(nu), s, longer))


def test_what_flows_keeps_its_usual_steps():
    x, s = block()[None], gripped(3)
    flows = {"yield_stress_pa": values(150.0), "viscosity_pa_s": values(5.0)}
    assert torch.equal(simulate(x, values(4e4), values(0.3), s, MEASURED, **flows)["substeps"], simulate(x, values(4e4), values(0.3), s, HERE, **flows)["substeps"])


def test_the_gradient_holds_with_measured_steps():
    x, s = block()[None], gripped(4)

    def last(E, config):
        out = simulate(x, E, values(0.3), s, config)
        return ((out["positions"][0, -1] - x[0]) * 1e3).square().sum(-1).mean(), int(out["substeps"].max())

    E = values(4e4).requires_grad_()
    result, count = last(E, MEASURED)
    result.backward()
    # E also changes how many steps are taken, by jumps that no gradient knows. The difference is taken at one number of them.
    same = replace(HERE, substeps_per_frame=count)
    with torch.no_grad():
        slope = float(last(values(4.08e4), same)[0] - last(values(3.92e4), same)[0]) / 1.6e3
    assert E.grad.item() == pytest.approx(slope, rel=0.05)
