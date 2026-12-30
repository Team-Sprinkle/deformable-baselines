import numpy as np
import pytest
import torch

pytest.importorskip("warp")
from joint_training.data.deform360_hands import MARKERS_CLOSED_M, PAD_ACROSS_M, PAD_ALONG_M, _kept, felt, finger_markers, pads_from_markers


def test_pads_follow_the_markers_and_not_the_released_pose():
    frames, rng = 30, np.random.default_rng(0)
    angle = np.linspace(0, 0.8, frames)
    turn = np.stack([np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) for a in angle])
    centre = np.stack([np.linspace(0, 0.1, frames), np.zeros(frames), np.full(frames, 0.3)], 1)
    room = np.linspace(0.02, 0.004, frames)
    square = 0.0145 * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])[:, [0, 2, 1]]  # in the plane of along and closing
    corners = np.full((frames, 14, 4, 3), np.nan)
    for marker, side in ((8, -1), (9, 1)):
        local = square + np.array([-PAD_ALONG_M, -PAD_ACROSS_M, 0.0]) + 0.5 * side * (room[:, None, None] + MARKERS_CLOSED_M) * np.array([0, 0, 1.0])
        corners[:, marker] = np.einsum("tij,tkj->tki", turn, local) + centre[:, None]
    corners[7, 8] = np.nan  # hidden for one frame
    rotation = torch.from_numpy(turn)[:, None].repeat(1, 4, 1, 1).float()
    released = torch.from_numpy(centre + rng.normal(0, 0.008, (frames, 3)))[:, None].repeat(1, 4, 1).float()
    poses, faces = pads_from_markers(corners, rotation, released, torch.tensor([1.0, -1.0, 1.0, -1.0]), torch.tensor([True, False]))
    middle = 0.5 * (faces[:, 0] + faces[:, 1])
    assert (middle - torch.from_numpy(centre))[3:-3].norm(dim=-1).max() < 5e-4
    assert ((faces[:, 1] - faces[:, 0]).norm(dim=-1) - torch.from_numpy(room))[3:-3].abs().max() < 5e-4
    torch.testing.assert_close(poses[3:-3, 0], rotation[3:-3, 0], atol=5e-3, rtol=0)
    assert ((faces[:, 1] - faces[:, 0]) * poses[:, 0, :, 2]).sum(-1).min() > 0  # each pad faces the other
    torch.testing.assert_close(faces[:, 2:], released[:, 2:])  # there is no second hand
    far, _ = pads_from_markers(corners, rotation, released + 0.3, torch.tensor([1.0, -1.0, 1.0, -1.0]), torch.tensor([True, False]))
    torch.testing.assert_close(far, poses)  # a released pose that is far off does no harm
    with pytest.raises(ValueError, match="not seen"):  # two hands, but the markers of one
        pads_from_markers(corners, rotation, released, torch.tensor([1.0, -1.0, 1.0, -1.0]), torch.tensor([True, True]))


def test_a_hand_feels_what_either_of_its_pads_feels():
    pressed = np.zeros((100, 2, 2), int)
    pressed[20:60, 0, 0], pressed[30:58, 0, 1] = 3, 2
    pressed[40:50, 1, 0] = 5  # only ever one pad
    touch = felt(pressed, 10, 80, 2)
    assert touch[:, :2].all(1).nonzero()[:, 0].tolist() == list(range(10, 50)) and touch[:, 2:].all(1).nonzero()[:, 0].tolist() == list(range(30, 40))
    assert not felt(pressed[:50], 10, 80, 2)[40:].any()  # the recording may end first


def test_an_episode_is_measured_once(tmp_path):
    calls = []
    make = lambda: calls.append(1) or {"corners": np.ones((3, 14, 4, 3))}
    for _ in range(2):
        assert _kept(tmp_path / "finger_markers.npz", make)["corners"].shape == (3, 14, 4, 3)
    assert len(calls) == 1 and [path.name for path in tmp_path.iterdir()] == ["finger_markers.npz"]
    episode = tmp_path / "rope" / "episode_0"
    (episode / "robot").mkdir(parents=True)
    (episode / "metadata.json").write_text('{"source_start_frame": 0}')
    with pytest.raises(FileNotFoundError, match="three cameras"):
        finger_markers(episode, 3)
