"""Adapter for aligned Deform360 episodes and optional derived trajectories."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import (
    ImageTransformConfig,
    load_rollout,
    make_sample,
    prepare_image_arrays,
    prepare_mask_arrays,
    physics_targets,
    select_views,
    transform_camera_poses,
)
from .deform360_grippers import load_deform360_grippers
from .deform360_scene import (
    Deform360SceneConfig, deform360_scene, lift_to_table, recorded_times_s, smooth_first_frame, velocity_from_before,
)
from .schema import validate_unified_sample


EpisodeLoaderFactory = Callable[[Path], Any]
TactileLoaderFactory = Callable[[Path], Any]


@dataclass(frozen=True)
class Deform360DatasetConfig:
    episode_dirs: Sequence[str | Path]
    num_input_views: int = 4
    num_target_views: int = 4
    target_has_input: bool = True
    frame_index: int = 0
    rollout_filename: str = "final_data.pkl"
    max_rollout_frames: int | None = None
    trusted_pickle: bool = False
    include_tactile: bool = False
    num_dynamic_frames: int = 0
    dynamic_frame_stride: int = 1
    select_motion_window: bool = False
    max_controller_object_distance_m: float | None = None
    include_dynamic_masks: bool = False
    fixed_object_points: int | None = None
    fixed_controller_points: int | None = None
    seed: int = 0
    image: ImageTransformConfig = field(default_factory=ImageTransformConfig)
    include_gripper_geometry: bool = False
    initial_surface_capacity: int | None = None
    include_scene: bool = False
    max_grippers: int = 2
    scene: Deform360SceneConfig = Deform360SceneConfig()


class Deform360Dataset(Dataset):
    """One unified sample per aligned Deform360 episode.

    Raw capture directories must first be converted to aligned episodes with the
    official Deform360 processing code. Trajectory supervision becomes valid
    only after the control-points stage produces ``final_data.pkl``.
    """

    source_name = "deform360"

    def __init__(
        self,
        config: Deform360DatasetConfig,
        *,
        episode_loader_factory: EpisodeLoaderFactory | None = None,
        tactile_loader_factory: TactileLoaderFactory | None = None,
    ):
        self.config = config
        if config.num_dynamic_frames < 0 or config.dynamic_frame_stride <= 0:
            raise ValueError("Dynamic frame count must be non-negative and stride positive")
        if config.initial_surface_capacity is not None and config.initial_surface_capacity < 1:
            raise ValueError("Initial surface capacity must be positive")
        if config.initial_surface_capacity is not None and config.fixed_object_points is not None:
            raise ValueError("Full surface initialization and fixed point subsampling are mutually exclusive")
        self.episode_dirs = [Path(path).resolve() for path in config.episode_dirs]
        if not self.episode_dirs:
            raise ValueError("At least one Deform360 episode is required")
        missing = [path for path in self.episode_dirs if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"Deform360 episode directories not found: {missing}")
        self.episode_loader_factory = episode_loader_factory or _official_episode_loader
        self.tactile_loader_factory = tactile_loader_factory or _official_tactile_loader

    @classmethod
    def from_prepared_root(
        cls, root: str | Path, **kwargs: Any
    ) -> "Deform360Dataset":
        root = Path(root)
        episode_dirs = sorted(path.parent for path in root.rglob(".prepared.json"))
        if not episode_dirs:
            raise ValueError(f"No prepared Deform360 episodes found below {root}")
        return cls(Deform360DatasetConfig(episode_dirs=episode_dirs, **kwargs))

    def __len__(self) -> int:
        return len(self.episode_dirs)

    @property
    def sequence_ids(self) -> tuple[str, ...]:
        return tuple(f"{path.parent.name}/{path.name}" for path in self.episode_dirs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_dir = self.episode_dirs[index]
        fps = 30.0
        metadata_path = episode_dir / "metadata.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            fps = float(metadata.get("fps", fps))
        rollout, has_trajectory = load_rollout(
            episode_dir / self.config.rollout_filename,
            trusted_pickle=self.config.trusted_pickle,
            fps=fps,
            max_frames=None,
        )
        frame_index = self.config.frame_index
        if self.config.select_motion_window and has_trajectory:
            frame_index = self._highest_motion_window(rollout)
        with RecordedSegment(self.episode_loader_factory(episode_dir), episode_dir) as episode:
            if frame_index < 0:
                frame_index += len(episode)
            frame = episode[frame_index]
        images = frame["images"]
        intrinsics = frame["intrinsics"]
        c2ws = np.asarray(frame["extrinsics"], dtype=np.float64)
        camera_names = [str(value) for value in frame["cameras"]]

        rng = np.random.default_rng(self.config.seed + index)
        input_indices, target_indices = select_views(
            len(images),
            self.config.num_input_views,
            self.config.num_target_views,
            target_has_input=self.config.target_has_input,
            rng=rng,
        )
        input_images, input_intr = prepare_image_arrays(
            [images[i] for i in input_indices],
            [intrinsics[i] for i in input_indices],
            self.config.image,
        )
        test_images, test_intr = prepare_image_arrays(
            [images[i] for i in target_indices],
            [intrinsics[i] for i in target_indices],
            self.config.image,
        )

        if has_trajectory:
            if self.config.include_gripper_geometry:
                total_frames = rollout["object_points_m"].shape[0]
                frame_indices = self._dynamic_frame_indices(frame_index, total_frames)
                controller_count = self.config.fixed_controller_points
                gripper_count = None
                if controller_count is not None:
                    from deform360.processing.control_points_stage import TAXELS_PER_GRIPPER

                    if controller_count % TAXELS_PER_GRIPPER:
                        raise ValueError("Fixed controller count must contain complete grippers")
                    gripper_count = controller_count // TAXELS_PER_GRIPPER
                rollout["gripper"] = load_deform360_grippers(
                    episode_dir, frame_indices, gripper_count=gripper_count, expected_num_frames=total_frames,
                )
            if self.config.include_scene:
                rollout["object_points_m"] = lift_to_table(rollout["object_points_m"], self.config.scene.floor_y_m)
                total_frames = rollout["object_points_m"].shape[0]
                scene, times = deform360_scene(
                    episode_dir, self._dynamic_frame_indices(frame_index, total_frames), total_frames,
                    gripper_count=self.config.max_grippers, config=self.config.scene,
                )
            before = None
            if self.config.include_scene:
                before = velocity_from_before(
                    rollout["object_points_m"], rollout["point_visibility"].bool() & rollout["motion_valid"].bool(),
                    recorded_times_s(episode_dir, total_frames), frame_index)
            rollout = self._slice_rollout(rollout, frame_index)
            if before is not None:
                rollout["initial_velocity_m_s"] = before
            if self.config.include_scene:
                rollout["timestamps_s"] = times
                rollout["object_points_m"] = smooth_first_frame(
                    rollout["object_points_m"], rollout["point_visibility"], self.config.scene.depth_noise_m)
            capacity = self.config.initial_surface_capacity
            if capacity is not None:
                visible = rollout["point_visibility"][0].bool()
                count = int(visible.sum())
                if not 0 < count <= capacity:
                    raise ValueError(f"{episode_dir}: initial surface has {count} points, capacity is {capacity}")
                # Keep the point IDs shared by frame-zero geometry and the tracked trajectory.
                for key in ("object_points_m", "object_colors", "point_visibility", "motion_valid"):
                    values = rollout[key][:, visible]
                    if key == "object_points_m":
                        padded = values[:, :1].expand(-1, capacity, 3).clone()
                    else:
                        padded = values.new_zeros((values.shape[0], capacity, *values.shape[2:]))
                    padded[:, :count] = values
                    rollout[key] = padded
                if before is not None:
                    rollout["initial_velocity_m_s"] = before.new_zeros(capacity, 3)
                    rollout["initial_velocity_m_s"][:count] = before[visible]
                rollout["initial_surface_m"] = rollout["object_points_m"][0]
                rollout["initial_surface_mask"] = torch.arange(capacity) < count
            rollout = self._fix_rollout_shapes(rollout)
        tactile = None
        if self.config.include_tactile:
            with self.tactile_loader_factory(episode_dir) as tactile_dataset:
                tactile_frame = tactile_dataset[frame_index]
            tactile = {
                str(name): torch.from_numpy(np.asarray(value, dtype=np.float32))
                for name, value in tactile_frame.items()
            }

        physical_class, e_norm, nu_norm, physics, has_physics = physics_targets(
            None, None, None
        )
        sample = make_sample(
            dataset_name=self.source_name,
            sample_id=str(episode_dir),
            sequence_id=f"{episode_dir.parent.name}/{episode_dir.name}",
            input_images=input_images,
            input_intr=input_intr,
            input_c2ws_metric=torch.from_numpy(c2ws[input_indices]).float(),
            test_images=test_images,
            test_intr=test_intr,
            test_c2ws_metric=torch.from_numpy(c2ws[target_indices]).float(),
            input_frame_idx=[frame_index] * len(input_indices),
            test_frame_idx=[frame_index] * len(target_indices),
            physical_class=physical_class,
            e_norm=e_norm,
            nu_norm=nu_norm,
            physics=physics,
            has_physics_label=has_physics,
            rollout=rollout,
            has_trajectory=has_trajectory,
            tactile=tactile,
            camera_names=camera_names,
            input_camera_idx=input_indices,
            test_camera_idx=target_indices,
        )
        if has_trajectory and self.config.include_scene:
            sample["scene"] = scene
        if self.config.num_dynamic_frames > 0:
            dynamic = self._load_dynamic_views(
                episode_dir,
                frame_index,
                target_indices,
                sample["metric"]["world_to_model"],
            )
            sample["dynamic"] = dynamic
        if "timestamp_us" in frame:
            sample["timestamp_us"] = torch.tensor(
                int(frame["timestamp_us"]), dtype=torch.long
            )
        validate_unified_sample(sample)
        return sample

    def _fix_rollout_shapes(self, rollout: dict[str, Any]) -> dict[str, Any]:
        object_count = self.config.fixed_object_points
        points = rollout.get("object_points_m")
        if object_count is not None and isinstance(points, torch.Tensor):
            if points.shape[1] < object_count:
                raise ValueError("Not enough tracked points for fixed batch shape")
            indices = torch.linspace(
                0, points.shape[1] - 1, object_count
            ).long()
            original_count = points.shape[1]
            if isinstance(rollout.get("initial_velocity_m_s"), torch.Tensor):
                rollout["initial_velocity_m_s"] = rollout["initial_velocity_m_s"][indices]
            for key in (
                "object_points_m",
                "object_colors",
                "point_visibility",
                "motion_valid",
            ):
                value = rollout.get(key)
                if isinstance(value, torch.Tensor) and value.shape[1] == original_count:
                    rollout[key] = value[:, indices]

        controller_count = self.config.fixed_controller_points
        controllers = rollout.get("controller_points_m")
        if controller_count is not None and isinstance(controllers, torch.Tensor):
            current = controllers.shape[1]
            if current > controller_count:
                indices = torch.linspace(0, current - 1, controller_count).long()
                controllers = controllers[:, indices]
            elif current < controller_count:
                padding = torch.full(
                    (
                        controllers.shape[0],
                        controller_count - current,
                        3,
                    ),
                    1000.0,
                    dtype=controllers.dtype,
                    device=controllers.device,
                )
                controllers = torch.cat([controllers, padding], dim=1)
            rollout["controller_points_m"] = controllers
        return rollout

    def _dynamic_frame_indices(self, start_frame: int, length: int) -> list[int]:
        if self.config.num_dynamic_frames > 0:
            count = self.config.num_dynamic_frames
        elif self.config.max_rollout_frames is not None:
            count = self.config.max_rollout_frames
        else:
            count = length
        stop = min(length, start_frame + count * self.config.dynamic_frame_stride)
        return list(range(start_frame, stop, self.config.dynamic_frame_stride))

    def _highest_motion_window(self, rollout: Mapping[str, Any]) -> int:
        controllers = rollout.get("controller_points_m")
        objects = rollout.get("object_points_m")
        if not isinstance(controllers, torch.Tensor) or controllers.shape[0] < 2:
            return self.config.frame_index
        length = controllers.shape[0]
        count = max(2, self.config.num_dynamic_frames)
        best_start = 0
        best_score = -1.0
        for start in range(length):
            indices = self._dynamic_frame_indices(start, length)
            if len(indices) < count:
                continue
            selected = controllers[indices]
            if (
                self.config.max_controller_object_distance_m is not None
                and isinstance(objects, torch.Tensor)
            ):
                distance = max(
                    self._bbox_distance(objects[frame], controllers[frame])
                    for frame in indices
                )
                if distance > self.config.max_controller_object_distance_m:
                    continue
            score = float(
                torch.linalg.vector_norm(selected[1:] - selected[:-1], dim=-1)
                .mean()
            )
            if score > best_score:
                best_score = score
                best_start = start
        return best_start

    @staticmethod
    def _bbox_distance(
        object_points: torch.Tensor, controller_points: torch.Tensor
    ) -> float:
        object_min, object_max = object_points.amin(0), object_points.amax(0)
        controller_min = controller_points.amin(0)
        controller_max = controller_points.amax(0)
        separation = torch.maximum(
            object_min - controller_max,
            controller_min - object_max,
        ).clamp_min(0.0)
        return float(torch.linalg.vector_norm(separation))

    def _slice_rollout(
        self, rollout: Mapping[str, Any], start_frame: int
    ) -> dict[str, Any]:
        total = rollout["object_points_m"].shape[0]
        indices = self._dynamic_frame_indices(start_frame, total)
        index_tensor = torch.tensor(indices, dtype=torch.long)
        time_keys = {
            "object_points_m",
            "object_colors",
            "point_visibility",
            "motion_valid",
            "controller_points_m",
            "timestamps_s",
        }
        return {
            key: value.index_select(0, index_tensor)
            if key in time_keys and isinstance(value, torch.Tensor)
            else value
            for key, value in rollout.items()
        }

    def _load_dynamic_views(
        self,
        episode_dir: Path,
        start_frame: int,
        camera_indices: Sequence[int],
        world_to_model: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        with RecordedSegment(self.episode_loader_factory(episode_dir), episode_dir) as episode:
            frame_indices = self._dynamic_frame_indices(start_frame, len(episode))
            images = []
            intrinsics = []
            c2ws_metric = []
            timestamps = []
            masks = []
            mask_files = []
            if self.config.include_dynamic_masks:
                try:
                    import h5py
                except ImportError as exc:
                    raise ImportError("Dynamic Deform360 masks require h5py") from exc
                mask_files = [
                    h5py.File(
                        episode_dir / episode.cameras[i] / "mask_refined.h5", "r"
                    )
                    for i in camera_indices
                ]
            try:
                for dynamic_index in frame_indices:
                    frame = episode[dynamic_index]
                    frame_images, frame_intrinsics = prepare_image_arrays(
                        [frame["images"][i] for i in camera_indices],
                        [frame["intrinsics"][i] for i in camera_indices],
                        self.config.image,
                    )
                    images.append(frame_images)
                    intrinsics.append(frame_intrinsics)
                    c2ws_metric.append(
                        torch.from_numpy(
                            np.asarray(frame["extrinsics"], dtype=np.float64)[camera_indices]
                        ).float()
                    )
                    timestamps.append(int(frame.get("timestamp_us", dynamic_index)))
                    if mask_files:
                        masks.append(
                            prepare_mask_arrays(
                                [mask_file["data"][dynamic_index] for mask_file in mask_files],
                                self.config.image,
                            )
                        )
            finally:
                for mask_file in mask_files:
                    mask_file.close()
        metric = torch.stack(c2ws_metric)
        model = transform_camera_poses(metric, world_to_model)
        result = {
            "images": torch.stack(images),
            "intr": torch.stack(intrinsics),
            "c2ws": model,
            "c2ws_metric": metric,
            "frame_indices": torch.tensor(frame_indices, dtype=torch.long),
            "timestamps_us": torch.tensor(timestamps, dtype=torch.long),
        }
        if masks:
            result["masks"] = torch.stack(masks)
        return result
class RecordedSegment:
    """The frames of an episode that its points and masks belong to.

    Preparing an episode cuts points and masks to the part with recorded motion, but copies the videos whole. Frame 0
    of the points is then frame ``source_start_frame`` of the videos.
    """

    def __init__(self, episode: Any, episode_dir: Path):
        self.episode = episode
        path = Path(episode_dir) / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        self.first, self.count = metadata.get("source_start_frame"), metadata.get("frame_num")
        self.place = str(episode_dir)

    def __enter__(self) -> "RecordedSegment":
        self.episode = self.episode.__enter__()
        whole = len(self.episode)
        if self.first is None or self.count is None:
            self.first, self.count = 0, whole
        elif whole == self.count:  # the videos are cut as well
            self.first = 0
        elif whole < self.first + self.count:
            self.episode.__exit__(None, None, None)
            raise ValueError(f"{self.place}: {whole} video frames, but its points are frames {self.first} to {self.first + self.count - 1}")
        return self

    def __exit__(self, *problem: Any) -> Any:
        return self.episode.__exit__(*problem)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Any:
        if not 0 <= index < self.count:
            raise IndexError(f"Frame {index} out of range 0..{self.count - 1}")
        return self.episode[self.first + index]

    @property
    def cameras(self) -> Any:
        return self.episode.cameras


def _official_episode_loader(episode_dir: Path) -> Any:
    try:
        from deform360 import MultiViewDataset
    except ImportError as exc:
        raise ImportError(
            "Install the Deform360 submodule with `pip install -e Deform360` "
            "or pass episode_loader_factory explicitly."
        ) from exc
    return MultiViewDataset(episode_dir)


def _official_tactile_loader(episode_dir: Path) -> Any:
    try:
        from deform360 import TactileDataset
    except ImportError as exc:
        raise ImportError(
            "Install the Deform360 submodule with `pip install -e Deform360` "
            "or pass tactile_loader_factory explicitly."
        ) from exc
    return TactileDataset(episode_dir)
