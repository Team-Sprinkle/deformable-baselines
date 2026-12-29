from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from joint_training import UnifiedDataLoader, UnifiedDataLoaderConfig
from joint_training.datasets import PreparedDeform360Dataset

from joint_training.data import (
    Deform360Dataset,
    Deform360DatasetConfig,
    EMPMDataset,
    EMPMDatasetConfig,
    HomogeneousBatchSampler,
    PhysAssetsDataset,
    PhysAssetsDatasetConfig,
    UnifiedDataset,
    build_unified_dataloader,
    extract_physgm_batch,
    transform_points,
    unified_collate,
    validate_unified_sample,
    write_physassets_data_list,
)
from joint_training.data.common import ImageTransformConfig, canonicalize_cameras, prepare_mask_arrays
from joint_training.data.common import load_rollout
from joint_training.data.deform360_processed import parse_metric_camera_file


IMAGE_CONFIG = ImageTransformConfig(
    resize_height=32,
    resize_width=32,
    square_crop=True,
    patch_size=16,
)


def _camera(tx: float, ty: float = 0.0) -> np.ndarray:
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 3] = (tx, ty, 1.5)
    return c2w


def test_physgm_camera_normalization_scales_origins_and_keeps_unit_axes() -> None:
    cameras = torch.tensor(np.stack([_camera(-0.2), _camera(0.2)]), dtype=torch.float32)
    normalized = canonicalize_cameras(cameras, cameras)
    assert normalized["scene_scale"].item() == pytest.approx(5.0)
    for name in ("input_c2ws", "test_c2ws"):
        actual = normalized[name]
        torch.testing.assert_close(actual[:, :3, :3], torch.eye(3).expand(2, -1, -1))
        torch.testing.assert_close(
            actual[:, :3, 3],
            transform_points(cameras[:, :3, 3], normalized["metric"]["world_to_model"]),
        )


def _write_rgba(path: Path, value: int, *, width: int = 48, height: int = 40) -> None:
    array = np.zeros((height, width, 4), dtype=np.uint8)
    array[..., :3] = value
    array[..., 3] = 255
    Image.fromarray(array, mode="RGBA").save(path)


def _write_rgb(path: Path, value: int, *, width: int = 48, height: int = 40) -> None:
    array = np.full((height, width, 3), value, dtype=np.uint8)
    Image.fromarray(array, mode="RGB").save(path)


def test_mask_transform_is_binary_and_matches_image_shape() -> None:
    mask = np.zeros((40, 48), dtype=np.uint8)
    mask[10:30, 15:35] = 1
    transformed = prepare_mask_arrays([mask, mask], IMAGE_CONFIG)
    assert transformed.shape == (2, 1, 32, 32)
    assert set(torch.unique(transformed).tolist()) <= {0.0, 1.0}


def _physassets_fixture(root: Path) -> Path:
    scene = root / "scene_a"
    scene.mkdir(parents=True)
    frames = []
    for index, tx in enumerate((-1.0, -0.5, 0.0, 0.5, 1.0)):
        name = f"{index:03d}.png"
        _write_rgba(scene / name, 20 + index)
        frames.append(
            {
                "file_path": name,
                "w2c": np.linalg.inv(_camera(tx)).tolist(),
                "h": 40,
                "w": 48,
                "fx": 45.0,
                "fy": 46.0,
                "cx": 24.0,
                "cy": 20.0,
            }
        )
    (scene / "pose.json").write_text(
        json.dumps({"scene_name": "scene-a", "frames": frames}), encoding="utf-8"
    )
    (scene / "physical.json").write_text(
        json.dumps({"material": "Fabric", "E": 100000.0, "nu": 0.3}),
        encoding="utf-8",
    )
    data_list = root / "physassets.txt"
    data_list.write_text("scene_a/pose.json\n", encoding="utf-8")
    return data_list


def _hand_fixture(sequence: Path) -> np.ndarray:
    """What the EMPM preprocessing leaves behind: a depth cloud and one hand mask per camera."""
    v, u = np.mgrid[:40, :48]
    places = np.stack((u * 0.002, v * 0.002, 0.01 * np.sin(u * 0.3)), -1)
    mask = np.zeros((40, 48), dtype=bool)
    mask[4:36, 4:44] = True
    (sequence / "pcd").mkdir()
    np.savez(sequence / "pcd" / "0.npz", points=np.stack([places] * 3), masks=np.ones((3, 40, 48), dtype=bool))
    for camera in range(3):
        folder = sequence / "mask" / str(camera) / "0"
        folder.mkdir(parents=True)
        Image.fromarray((mask * 255).astype(np.uint8)).save(folder / "0.png")
        (sequence / "mask" / f"mask_info_{camera}.json").write_text('{"0": "hand"}', encoding="utf-8")
    return places[mask][::200]


def _empm_fixture(root: Path, *, with_rollout: bool = True) -> Path:
    sequence = root / "cloth_sequence"
    intrinsics = []
    c2ws = []
    for camera, tx in enumerate((-0.5, 0.0, 0.5)):
        color = sequence / "color" / str(camera)
        depth = sequence / "depth" / str(camera)
        color.mkdir(parents=True)
        depth.mkdir(parents=True)
        intrinsic = np.array(
            [[45.0, 0.0, 24.0], [0.0, 46.0, 20.0], [0.0, 0.0, 1.0]]
        )
        intrinsics.append(intrinsic.tolist())
        c2ws.append(_camera(tx))
        for frame in range(3):
            _write_rgb(color / f"{frame}.png", 40 + camera + frame)
            np.save(depth / f"{frame}.npy", np.full((40, 48), 0.8 + frame * 0.01))
    metadata = {
        "intrinsics": intrinsics,
        "serial_numbers": ["cam0", "cam1", "cam2"],
        "fps": 30,
        "WH": [48, 40],
        "frame_num": 3,
    }
    (sequence / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with (sequence / "calibrate.pkl").open("wb") as handle:
        pickle.dump(np.stack(c2ws), handle)

    if with_rollout:
        time_steps, points, controllers = 4, 5, 6
        hand = _hand_fixture(sequence)
        rollout = {
            "object_points": np.arange(time_steps * points * 3, dtype=np.float32).reshape(
                time_steps, points, 3
            )
            / 100.0,
            "object_colors": np.full((time_steps, points, 3), 0.5, dtype=np.float32),
            "object_visibilities": np.ones((time_steps, points), dtype=bool),
            "object_motions_valid": np.ones((time_steps, points), dtype=bool),
            "controller_points": np.broadcast_to(hand[:controllers], (time_steps, controllers, 3)).astype(np.float32),
            "surface_points": np.zeros((0, 3), dtype=np.float32),
            "interior_points": np.zeros((0, 3), dtype=np.float32),
        }
        with (sequence / "final_data.pkl").open("wb") as handle:
            pickle.dump(rollout, handle)
    return sequence


def test_physassets_adapter_matches_physgm_contract(tmp_path: Path) -> None:
    dataset = PhysAssetsDataset(
        PhysAssetsDatasetConfig(
            data_list=_physassets_fixture(tmp_path),
            num_input_views=2,
            num_target_views=3,
            image=IMAGE_CONFIG,
        )
    )
    sample = dataset[0]
    validate_unified_sample(sample)
    assert sample["input_images"].shape == (2, 4, 32, 32)
    assert sample["test_images"].shape == (3, 4, 32, 32)
    assert len(sample["input_camera_names"]) == 2
    assert len(sample["test_camera_names"]) == 3
    assert sample["physical_class"].item() == 4
    assert sample["supervision"] == {
        "has_rendering": True,
        "has_physics_label": True,
        "has_trajectory": False,
        "has_depth": False,
        "has_tactile": False,
    }
    identity = sample["metric"]["model_to_world"] @ sample["metric"]["world_to_model"]
    torch.testing.assert_close(identity, torch.eye(4), atol=1e-5, rtol=1e-5)
    assert sample["scene"]["body_position"].shape == (50, 0, 3)
    assert sample["scene"]["plane_normal"].tolist() == [0.0, 1.0, 0.0]
    points = torch.tensor([[0.1, 0.2, 0.3]])
    model_points = transform_points(points, sample["metric"]["world_to_model"])
    restored = transform_points(model_points, sample["metric"]["model_to_world"])
    torch.testing.assert_close(restored, points, atol=1e-5, rtol=1e-5)


def test_physassets_manifest_builder(tmp_path: Path) -> None:
    _physassets_fixture(tmp_path)
    output = tmp_path / "generated-scenes.txt"
    stats = write_physassets_data_list(tmp_path, output)
    assert stats == {"discovered": 1, "written": 1, "missing_physics": 0}
    assert output.read_text().strip().endswith("scene_a/pose.json")


def test_empm_adapter_adds_rgbd_and_rollout(tmp_path: Path) -> None:
    sequence = _empm_fixture(tmp_path)
    dataset = EMPMDataset(
        EMPMDatasetConfig(
            sequence_dirs=[sequence],
            trusted_pickle=True,
            image=IMAGE_CONFIG,
        )
    )
    sample = dataset[0]
    validate_unified_sample(sample)
    assert sample["input_images"].shape == (3, 4, 32, 32)
    assert sample["aux"]["input_depth_m"].shape == (3, 1, 32, 32)
    assert sample["rollout"]["object_points_m"].shape == (4, 5, 3)
    assert sample["rollout"]["controller_points_m"].shape == (4, 6, 3)
    assert sample["scene"]["body_position"].shape[0] == 4 and sample["scene"]["body_position"].shape[1] >= 1
    assert sample["scene"]["gravity"].tolist() == pytest.approx([0.0, 0.0, -9.8])
    assert sample["supervision"]["has_trajectory"] is True
    assert sample["supervision"]["has_physics_label"] is False


def test_empm_raw_sequence_does_not_invent_trajectory(tmp_path: Path) -> None:
    sequence = _empm_fixture(tmp_path, with_rollout=False)
    sample = EMPMDataset(
        EMPMDatasetConfig(
            sequence_dirs=[sequence],
            trusted_pickle=True,
            image=IMAGE_CONFIG,
        )
    )[0]
    assert sample["supervision"]["has_trajectory"] is False
    assert sample["rollout"]["object_points_m"] is None


def test_safe_npz_rollout_does_not_require_pickle_trust(tmp_path: Path) -> None:
    time_steps, points, controllers = 3, 4, 2
    rollout_path = tmp_path / "rollout.npz"
    np.savez_compressed(
        rollout_path,
        object_points=np.zeros((time_steps, points, 3), dtype=np.float32),
        object_colors=np.ones((time_steps, points, 3), dtype=np.float32),
        object_visibilities=np.ones((time_steps, points), dtype=bool),
        object_motions_valid=np.ones((time_steps, points), dtype=bool),
        controller_points=np.zeros((time_steps, controllers, 3), dtype=np.float32),
        surface_points=np.zeros((0, 3), dtype=np.float32),
        interior_points=np.zeros((0, 3), dtype=np.float32),
    )
    rollout, available = load_rollout(
        rollout_path,
        trusted_pickle=False,
        fps=20.0,
    )
    assert available is True
    assert rollout["object_points_m"].shape == (3, 4, 3)
    torch.testing.assert_close(
        rollout["timestamps_s"], torch.tensor([0.0, 0.05, 0.1])
    )


def test_processed_metric_camera_parser_returns_c2w(tmp_path: Path) -> None:
    camera_file = tmp_path / "metric.txt"
    camera_file.write_text(
        "# header\n"
        "1 1280 720 1000 1001 640 360 0 0 0 0 cam0 "
        "1 0 0 0 0.1 0.2 0.3\n",
        encoding="utf-8",
    )
    camera = parse_metric_camera_file(camera_file)["cam0"]
    np.testing.assert_allclose(
        camera["intrinsics"],
        np.array([[1000.0, 0.0, 640.0], [0.0, 1001.0, 360.0], [0.0, 0.0, 1.0]]),
    )
    np.testing.assert_allclose(camera["c2w"][:3, 3], [-0.1, -0.2, -0.3])


class _FakeEpisode:
    def __init__(self, _path: Path):
        self.length = 3

    def __len__(self):
        return self.length

    def __getitem__(self, index: int):
        cameras = [f"cam{i}" for i in range(5)]
        return {
            "images": [np.full((40, 48, 3), 60 + i, dtype=np.uint8) for i in range(5)],
            "intrinsics": [
                np.array([[45.0, 0.0, 24.0], [0.0, 46.0, 20.0], [0.0, 0.0, 1.0]])
                for _ in range(5)
            ],
            "extrinsics": [_camera(-1.0 + 0.5 * i) for i in range(5)],
            "cameras": cameras,
            "frame_idx": index,
            "timestamp_us": 1000 + index,
        }

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


def test_deform360_adapter_uses_same_interface(tmp_path: Path) -> None:
    episode = tmp_path / "episode_0000"
    episode.mkdir()
    sample = Deform360Dataset(
        Deform360DatasetConfig(
            episode_dirs=[episode],
            num_input_views=2,
            num_target_views=3,
            image=IMAGE_CONFIG,
        ),
        episode_loader_factory=_FakeEpisode,
    )[0]
    validate_unified_sample(sample)
    assert sample["input_images"].shape == (2, 4, 32, 32)
    assert sample["test_images"].shape == (3, 4, 32, 32)
    assert sample["timestamp_us"].item() == 1000
    assert sample["supervision"]["has_trajectory"] is False
    assert sample["supervision"]["has_physics_label"] is False


def test_deform360_adapter_loads_dynamic_rendering_targets(tmp_path: Path) -> None:
    episode = tmp_path / "episode_0000"
    episode.mkdir()
    sample = Deform360Dataset(
        Deform360DatasetConfig(
            episode_dirs=[episode],
            num_input_views=2,
            num_target_views=3,
            num_dynamic_frames=2,
            image=IMAGE_CONFIG,
        ),
        episode_loader_factory=_FakeEpisode,
    )[0]
    assert sample["dynamic"]["images"].shape == (2, 3, 4, 32, 32)
    assert sample["dynamic"]["intr"].shape == (2, 3, 4)
    assert sample["dynamic"]["c2ws"].shape == (2, 3, 4, 4)
    torch.testing.assert_close(sample["dynamic"]["c2ws"][0], sample["test_c2ws"])
    assert sample["dynamic"]["frame_indices"].tolist() == [0, 1]


def test_deform360_selects_and_aligns_high_motion_window(tmp_path: Path) -> None:
    episode = tmp_path / "episode_0000"
    episode.mkdir()
    controllers = np.zeros((4, 1, 3), dtype=np.float32)
    controllers[2:, 0, 0] = 1.0
    objects = np.zeros((4, 2, 3), dtype=np.float32)
    objects[:, :, 0] = np.arange(4)[:, None]
    objects[:, 1, 1] = 0.01
    np.savez_compressed(
        episode / "rollout.npz",
        object_points=objects,
        object_colors=np.zeros((4, 2, 3), dtype=np.float32),
        object_visibilities=np.ones((4, 2), dtype=bool),
        object_motions_valid=np.ones((4, 2), dtype=bool),
        controller_points=controllers,
        surface_points=np.zeros((0, 3), dtype=np.float32),
        interior_points=np.zeros((0, 3), dtype=np.float32),
    )
    sample = Deform360Dataset(
        Deform360DatasetConfig(
            episode_dirs=[episode],
            num_input_views=2,
            num_target_views=3,
            num_dynamic_frames=2,
            select_motion_window=True,
            rollout_filename="rollout.npz",
            initial_surface_capacity=3,
            image=IMAGE_CONFIG,
        ),
        episode_loader_factory=_FakeEpisode,
    )[0]
    assert sample["dynamic"]["frame_indices"].tolist() == [1, 2]
    assert sample["input_frame_idx"].tolist() == [1, 1]
    assert sample["rollout"]["controller_points_m"].shape[0] == 2
    assert sample["rollout"]["controller_points_m"][1, 0, 0].item() == 1.0
    assert sample["rollout"]["object_points_m"].shape[1] == 3
    assert not sample["rollout"]["point_visibility"][:, 2].any()
    surface = sample["rollout"]["initial_surface_m"]
    mask = sample["rollout"]["initial_surface_mask"]
    assert mask.tolist() == [True, True, False]
    torch.testing.assert_close(surface[mask], torch.from_numpy(objects[1]))


def test_deform360_loads_pad_geometry_for_the_same_rollout_frames(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "Deform360"))
    robot = pytest.importorskip("deform360.robot")
    episode = tmp_path / "episode_0"
    (episode / "robot").mkdir(parents=True)
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, :3, 3] = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]
    poses[2, :3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    openings = np.array([0.05, 0.06, 0.09])
    actions = np.zeros((3, 5, 3))
    actions[:, 0] = poses[:, :3, 3]
    actions[:, 1:4] = poses[:, :3, :3]
    actions[:, 4, 0] = openings
    robot.save_robot_state(episode / "robot" / "robot.npz", robot.RobotState(actions, poses, openings, False))
    np.savez(
        episode / "rollout.npz", object_points=np.zeros((3, 2, 3), dtype=np.float32),
        object_colors=np.zeros((3, 2, 3), dtype=np.float32),
        object_visibilities=np.ones((3, 2), dtype=bool), object_motions_valid=np.ones((3, 2), dtype=bool),
        controller_points=np.zeros((3, 768, 3), dtype=np.float32),
        surface_points=np.zeros((0, 3), dtype=np.float32), interior_points=np.zeros((0, 3), dtype=np.float32),
    )
    dataset = Deform360Dataset(Deform360DatasetConfig(
        episode_dirs=[episode], rollout_filename="rollout.npz", frame_index=1, max_rollout_frames=2,
        fixed_controller_points=1536, include_gripper_geometry=True, image=IMAGE_CONFIG,
    ), episode_loader_factory=_FakeEpisode)
    geometry = unified_collate([dataset[0], dataset[0]])["rollout"]["gripper"]
    assert geometry["frame_indices"].tolist() == [[1, 2], [1, 2]]
    assert geometry["valid_grippers"].tolist() == [[True, False], [True, False]]
    torch.testing.assert_close(geometry["poses_world"][0, :, 0], torch.tensor(poses[1:], dtype=torch.float32))
    torch.testing.assert_close(geometry["openings_m"][0, :, 0], torch.tensor([0.06, 0.09]))
    corners = geometry["pad_corners_m"][0, :, 0]
    width_vector = corners[:, 0, 1] - corners[:, 0, 0]
    torch.testing.assert_close(width_vector, torch.tensor([[0.0, 0.064, 0.0], [-0.064, 0.0, 0.0]]))
    gap = (corners[:, 1, 0] - corners[:, 0, 0]).norm(dim=-1)
    assert gap[1] > gap[0]


def test_prepared_deform360_filters_static_controllers(tmp_path: Path) -> None:
    for name, moving in (("static", False), ("moving", True)):
        episode = tmp_path / name / "episode_0"
        episode.mkdir(parents=True)
        (episode / ".prepared.json").write_text("{}", encoding="utf-8")
        controller = np.zeros((2, 1, 3), dtype=np.float32)
        if moving:
            controller[1, 0, 0] = 0.01
        np.savez_compressed(episode / "rollout.npz", controller_points=controller)
    dataset = PreparedDeform360Dataset(
        tmp_path,
        min_controller_motion_m=1e-5,
    )
    assert len(dataset) == 1
    assert dataset.episode_dirs[0].parent.name == "moving"


def test_homogeneous_sampler_and_collate(tmp_path: Path) -> None:
    physassets = PhysAssetsDataset(
        PhysAssetsDatasetConfig(
            data_list=_physassets_fixture(tmp_path / "pa"),
            num_input_views=2,
            num_target_views=3,
            image=IMAGE_CONFIG,
        )
    )
    empm = EMPMDataset(
        EMPMDatasetConfig(
            sequence_dirs=[_empm_fixture(tmp_path / "empm")],
            trusted_pickle=True,
            image=IMAGE_CONFIG,
        )
    )
    unified = UnifiedDataset({"physassets": physassets, "empm": empm})
    sampler = HomogeneousBatchSampler(
        unified,
        {"physassets": 1, "empm": 1},
        shuffle=False,
    )
    loader = DataLoader(
        unified,
        batch_sampler=sampler,
        collate_fn=unified_collate,
        num_workers=0,
    )
    batches = list(loader)
    assert [batch["dataset_name"] for batch in batches] == [
        ["physassets"],
        ["empm"],
    ]
    for batch in batches:
        model_batch = extract_physgm_batch(batch)
        assert model_batch["input_images"].ndim == 5
        assert model_batch["input_c2ws"].ndim == 4


def test_class_based_unified_dataloader(tmp_path: Path) -> None:
    physassets = PhysAssetsDataset(
        PhysAssetsDatasetConfig(
            data_list=_physassets_fixture(tmp_path / "pa_class"),
            num_input_views=2,
            num_target_views=3,
            image=IMAGE_CONFIG,
        )
    )
    data = UnifiedDataLoader(
        {"physassets": physassets},
        {"physassets": 1},
        UnifiedDataLoaderConfig(
            num_workers=0,
            pin_memory=False,
            shuffle=False,
        ),
    )
    batch = next(iter(data))
    assert batch["dataset_name"] == ["physassets"]
    assert data.sampler is data.batch_sampler
    data.set_epoch(2)


def test_pickle_requires_explicit_trust(tmp_path: Path) -> None:
    sequence = _empm_fixture(tmp_path)
    dataset = EMPMDataset(
        EMPMDatasetConfig(
            sequence_dirs=[sequence],
            trusted_pickle=False,
            image=IMAGE_CONFIG,
        )
    )
    with pytest.raises(ValueError, match="trusted_pickle"):
        dataset[0]


def test_distributed_sampler_has_equal_batch_count(tmp_path: Path) -> None:
    physassets = PhysAssetsDataset(
        PhysAssetsDatasetConfig(
            data_list=_physassets_fixture(tmp_path),
            num_input_views=2,
            num_target_views=3,
            image=IMAGE_CONFIG,
        )
    )
    unified = UnifiedDataset({"physassets": physassets})
    rank0 = HomogeneousBatchSampler(
        unified, 1, shuffle=False, rank=0, world_size=2, drop_last=False
    )
    rank1 = HomogeneousBatchSampler(
        unified, 1, shuffle=False, rank=1, world_size=2, drop_last=False
    )
    assert len(rank0) == len(rank1) == 1
    assert len(list(rank0)) == len(list(rank1)) == 1


def test_dataloader_factory_uses_homogeneous_batches(tmp_path: Path) -> None:
    physassets = PhysAssetsDataset(
        PhysAssetsDatasetConfig(
            data_list=_physassets_fixture(tmp_path / "pa"),
            num_input_views=2,
            num_target_views=3,
            image=IMAGE_CONFIG,
        )
    )
    empm = EMPMDataset(
        EMPMDatasetConfig(
            sequence_dirs=[_empm_fixture(tmp_path / "empm")],
            trusted_pickle=True,
            image=IMAGE_CONFIG,
        )
    )
    loader, sampler = build_unified_dataloader(
        {"physassets": physassets, "empm": empm},
        {"physassets": 1, "empm": 1},
        num_workers=0,
        pin_memory=False,
        shuffle=False,
    )
    assert len(sampler) == 2
    assert [batch["dataset_name"] for batch in loader] == [
        ["physassets"],
        ["empm"],
    ]


def test_a_hand_is_followed_when_it_turns_and_a_bad_track_is_ignored() -> None:
    from joint_training.data.empm import rigid_motion

    hand = torch.rand(12, 3, generator=torch.Generator().manual_seed(0)) * 0.05
    angle = torch.tensor(0.6)
    turn = torch.tensor([[angle.cos(), -angle.sin(), 0.0], [angle.sin(), angle.cos(), 0.0], [0.0, 0.0, 1.0]])
    later = hand @ turn.T + torch.tensor([0.1, 0.0, 0.2])
    later[3] += 0.05
    rotation, position, origin = rigid_motion(torch.stack((hand, later)), torch.ones(12))
    torch.testing.assert_close(rotation, torch.stack((torch.eye(3), turn)), rtol=0, atol=0.02)
    torch.testing.assert_close(position[1], turn @ origin + torch.tensor([0.1, 0.0, 0.2]), rtol=0, atol=2e-3)


def test_hidden_places_become_parts_of_the_nearest_hand() -> None:
    from joint_training.data.empm import empm_scene
    from joint_training.data.scene import validate_scene

    sheet = torch.cartesian_prod(torch.arange(40) * 0.002, torch.arange(40) * 0.002, torch.zeros(1))
    seen = torch.cat((sheet, sheet + torch.tensor([0.0, 0.3, 0.0])))
    tracks = seen[::100].repeat(3, 1, 1)
    tracks[:, tracks[0, :, 1] > 0.2, 2] += torch.tensor([0.0, 0.05, 0.1])[:, None]  # only the second hand rises
    rollout = {"object_points_m": torch.rand(1, 50, 3) * 0.1, "controller_points_m": tracks, "timestamps_s": torch.arange(3) / 30}
    view = torch.tensor([0.0, 0.0, -1.0]).expand(len(seen), 3)
    table = torch.rand(500, 3) * torch.tensor([0.1, 0.1, 0.002]) + torch.tensor([0.0, 0.0, 0.009])
    scene = empm_scene(rollout, seen, view, table, hidden=[[0.0, 0.28, 0.02]])
    validate_scene(scene, 3)
    assert scene["plane_point"][2] == pytest.approx(0.01, abs=5e-4)  # as the cameras saw it
    rise = scene["body_position"][2, :, 2] - scene["body_position"][0, :, 2]
    assert rise[-1] == pytest.approx(0.1, abs=1e-3)
    assert len(rise) == 1 + len(empm_scene(rollout, seen, view, table)["body_planes"])
    assert set((rise * 10).round().tolist()) == {0.0, 1.0}


def test_a_hand_is_as_far_from_the_object_as_the_cameras_saw() -> None:
    from joint_training.data.empm import outside_the_object

    planes = torch.cat((torch.cat((torch.eye(3), -torch.eye(3))), torch.full((6, 1), 0.01)), 1)  # a cube of 2 cm
    points = torch.tensor([[0.004, 0.0, 0.0], [0.0, 0.03, 0.0]])
    moved = outside_the_object(planes, torch.zeros(3), points, 0.003)
    torch.testing.assert_close(moved[:, 3], torch.tensor([0.001, 0.01, 0.01, 0.01, 0.01, 0.01]))


def test_a_deform360_finger_is_the_wedge_of_the_gripper_design() -> None:
    from joint_training.data.deform360_scene import finger_planes

    facing = torch.tensor([1.0, -1.0])
    planes = finger_planes(torch.full((2,), 0.032), torch.full((2,), 0.0125), facing)
    torch.testing.assert_close(planes[..., :3].norm(dim=-1), torch.ones(planes.shape[:2]))
    for finger, side in enumerate((1.0, -1.0)):
        thickness = []
        for from_tip in (0.001, 0.0334, 0.0634, 0.11):  # the mesh is 1.5, 19.3, 30.2 and 39 mm thick there, the pad 2.1 mm
            depth = torch.linspace(-0.01, 0.06, 7001)
            place = torch.stack((torch.full_like(depth, 0.032 - from_tip), torch.zeros_like(depth), -side * depth), 1)
            inside = (place @ planes[finger, :, :3].T <= planes[finger, :, 3]).all(1)
            assert depth[inside].min() == pytest.approx(0.0, abs=2e-5)  # the pad face
            thickness.append(depth[inside].max().item() * 1e3)
        assert thickness == pytest.approx([4.2, 21.4, 32.3, 41.1], abs=1.5)


def test_photos_come_from_the_same_moment_as_the_points(tmp_path) -> None:
    import json

    from joint_training.data.deform360 import RecordedSegment

    class Video:
        cameras = ("a", "b")

        def __init__(self, count):
            self.count = count

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def __len__(self):
            return self.count

        def __getitem__(self, index):
            return index

    def read(count, **metadata):
        (tmp_path / "metadata.json").write_text(json.dumps(metadata))
        with RecordedSegment(Video(count), tmp_path) as segment:
            return len(segment), segment[0], segment[len(segment) - 1], segment.cameras

    assert read(364, source_start_frame=151, frame_num=151) == (151, 151, 301, ("a", "b"))
    assert read(151, source_start_frame=151, frame_num=151)[:3] == (151, 0, 150)  # videos already cut
    assert read(40, fps=30.0)[:3] == (40, 0, 39)  # not cut at all
    with pytest.raises(ValueError):
        read(200, source_start_frame=151, frame_num=151)
    (tmp_path / "metadata.json").write_text(json.dumps({"source_start_frame": 5, "frame_num": 10}))
    with RecordedSegment(Video(50), tmp_path) as segment, pytest.raises(IndexError):
        segment[10]
