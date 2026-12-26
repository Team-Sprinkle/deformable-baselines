"""Known-answer checks for the shared contact law. Needs a CUDA device and Warp."""

import pytest
import torch

wp = pytest.importorskip("warp")
if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)

from joint_training.surface_contact import SPHERE, SurfacePatches, pad_patches, rollout

MATERIAL = dict(E_pa=5e4, nu=0.3, density=1000.0, dx=0.005)


def block(size=0.03, spacing=0.0025):
    axis = torch.arange(-size / 2 + spacing / 2, size / 2, spacing)
    return torch.cartesian_prod(axis, axis, axis).cuda()


def pads(offsets, gaps, half=0.012):
    """Two facing square pads along x; offsets lift both along z."""
    frames = []
    for lift, gap in zip(offsets, gaps):
        jaws = []
        for x in (-gap / 2, gap / 2):
            jaws.append([[x, -half, lift - half], [x, half, lift - half], [x, -half, lift + half]])
        frames.append(jaws)
    return pad_patches(torch.tensor(frames, dtype=torch.float32).cuda(), rows=12, cols=12)


def lift(friction, gap_end=None):
    squeeze = [0.030, 0.028, 0.026, 0.024]
    height = [0.0] * 4 + [0.002 * i for i in range(1, 16)]
    gaps = squeeze + [0.024] * 15
    if gap_end is not None:
        gaps[-5:] = [gap_end] * 5
    patches = pads(height, gaps)
    points, _ = rollout(block(), [1 / 30] * (len(height) - 1), patches, gravity=(0, 0, -9.8), friction=friction, **MATERIAL)
    return points.mean(1)[:, 2]


def test_free_fall_matches_gravity():
    points, _ = rollout(block(), [0.02] * 4, None, gravity=(0, 0, -9.8), friction=0.5, **MATERIAL)
    assert points.mean(1)[-1, 2].item() == pytest.approx(-0.5 * 9.8 * 0.08**2, rel=0.03)


def test_two_pads_lift_by_friction():
    assert lift(1.0)[-1].item() == pytest.approx(0.030, abs=0.005)


def test_frictionless_pads_drop_the_object():
    assert lift(0.0)[-1].item() < -0.05


def test_opening_pads_release():
    height = lift(1.0, gap_end=0.05)
    assert height[-6] > 0.010
    assert height[-1] < height[-6] - 0.03


def test_single_surface_pushes():
    centers = torch.tensor([[[-0.027 + 0.002 * t, 0.0, 0.0]] for t in range(16)]).cuda()
    patches = SurfacePatches(centers, torch.zeros_like(centers), torch.tensor([0.010]).cuda(), torch.zeros(1).long().cuda(), SPHERE)
    points, _ = rollout(block(), [1 / 30] * 15, patches, gravity=(0, 0, 0), friction=0.3, **MATERIAL)
    assert points.mean(1)[-1, 0] > 0.010


def test_floor_supports_the_object():
    plane = (torch.tensor([0.0, 0.0, -0.015]), torch.tensor([0.0, 0.0, 1.0]))
    points, _ = rollout(block(), [1 / 30] * 10, None, gravity=(0, 0, -9.8), friction=0.5, plane=plane, **MATERIAL)
    assert abs(points.mean(1)[-1, 2].item()) < 0.004


def test_balanced_start_keeps_the_observed_shape():
    """A soft bar held at one end must not sag again from its observed shape."""
    bar = torch.cartesian_prod(*(torch.arange(-n / 2 + 0.00125, n / 2, 0.0025) for n in (0.02, 0.06, 0.02))).cuda()
    grip = pads([0.0] * 11, [0.018] * 11)
    grip.positions[..., 1] -= 0.018
    grip.bonded = True
    drift = []
    for iterations in (0, 3):
        points, _ = rollout(bar, [1 / 30] * 10, grip, gravity=(0, 0, -9.8), friction=0.0, balance_iterations=iterations, **MATERIAL)
        drift.append((points[-1] - bar).norm(dim=-1).max().item())
    assert drift[0] > 0.002
    assert drift[1] < 0.2 * drift[0]


def end_held_bar(clamped):
    """Slide a bar held at one end; report how far it turned about the grip axis (x)."""
    bar = torch.cartesian_prod(*(torch.arange(-n / 2 + 0.00125, n / 2, 0.0025) for n in (0.02, 0.08, 0.02))).cuda()
    grip = pads([0.0] * 21, [0.016] * 21)
    grip.positions[..., 1] += -0.028 + 0.0015 * torch.arange(21).cuda()[:, None]
    grip.bonded, grip.clamped = True, clamped
    points, _ = rollout(bar, [1 / 30] * 20, grip, gravity=(0, 0, -9.8), friction=1.0, balance_iterations=3,
                        **{**MATERIAL, "E_pa": 2e5})
    held = (bar[:, 1] + 0.028).abs() < 0.010
    a, b = bar[held][:, 1:], points[-1][held][:, 1:]
    a, b = a - a.mean(0), b - b.mean(0)
    turn = torch.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    return abs(torch.rad2deg(turn).item())


def test_clamped_pair_stops_rotation_in_the_grip():
    loose, clamped = end_held_bar(False), end_held_bar(True)
    print(f"rotation in the grip: faces only {loose:.2f} deg, clamped {clamped:.2f} deg")
    assert clamped < 0.5


def test_clamped_pair_grasps_lifts_and_releases():
    height = [0.0] * 4 + [0.002 * i for i in range(1, 16)]
    grip = pads(height, [0.034, 0.030, 0.027, 0.026] + [0.026] * 10 + [0.05] * 5)
    grip.clamped = True
    points, _ = rollout(block(), [1 / 30] * 18, grip, gravity=(0, 0, -9.8), friction=1.0,
                        plane=(torch.tensor([0.0, 0.0, -0.015]), torch.tensor([0.0, 0.0, 1.0])), **MATERIAL)
    z = points.mean(1)[:, 2]
    assert z[13].item() == pytest.approx(0.020, abs=0.004)
    print("height mm", (z * 1000).round().tolist())
    # The soft block lands and bounces between frames; falling half the lift proves release.
    assert z[14:].min().item() < 0.010
