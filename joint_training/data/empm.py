"""Adapter for released EMPM RGB-D sequences and derived rollout targets."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
from scipy.sparse.csgraph import connected_components
import torch
from torch.utils.data import Dataset

from .common import (
    ImageTransformConfig,
    load_rollout,
    make_sample,
    physics_targets,
    prepare_views,
    select_views,
    trusted_pickle_load,
)
from .scene import make_bodies, make_scene
from .schema import validate_unified_sample


@dataclass(frozen=True)
class EMPMSceneConfig:
    """How the recording touches the objects. Nothing here may depend on the clip or the object."""

    gravity: tuple[float, float, float] = (0.0, 0.0, -9.8)
    table_friction: float = 1.0  # with the object, not measured
    # A hand is made of pieces this wide, since a whole hand is not convex, and this thick behind the skin
    # that the cameras see: about a finger.
    hand_piece_m: float = 0.03
    hand_thickness_m: float = 0.018
    # Clip name -> places of finger ends and palms that the object hides from every camera in the first
    # frame, marked by a person. They say where the hand is, not how contact works. A training label:
    # it must never reach the model.
    hidden_hand: Mapping[str, Sequence[Sequence[float]]] = field(default_factory=dict)


@dataclass(frozen=True)
class EMPMDatasetConfig:
    sequence_dirs: Sequence[str | Path]
    num_input_views: int = 3
    num_target_views: int = 3
    target_has_input: bool = True
    frame_index: int = 0
    rollout_filename: str = "final_data.pkl"
    max_rollout_frames: int | None = None
    trusted_pickle: bool = False
    seed: int = 0
    image: ImageTransformConfig = field(default_factory=ImageTransformConfig)
    scene: EMPMSceneConfig = EMPMSceneConfig()


class EMPMDataset(Dataset):
    """One unified sample per released EMPM interaction sequence."""

    source_name = "empm"

    def __init__(self, config: EMPMDatasetConfig):
        self.config = config
        self.sequence_dirs = [Path(path).resolve() for path in config.sequence_dirs]
        if not self.sequence_dirs:
            raise ValueError("At least one EMPM sequence directory is required")
        missing = [path for path in self.sequence_dirs if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"EMPM sequence directories not found: {missing}")

    @classmethod
    def from_root(
        cls, root: str | Path, **kwargs: Any
    ) -> "EMPMDataset":
        root = Path(root)
        sequence_dirs = sorted(
            path for path in root.iterdir() if (path / "metadata.json").is_file()
        )
        return cls(EMPMDatasetConfig(sequence_dirs=sequence_dirs, **kwargs))

    def __len__(self) -> int:
        return len(self.sequence_dirs)

    @property
    def sequence_ids(self) -> tuple[str, ...]:
        return tuple(path.name for path in self.sequence_dirs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sequence_dir = self.sequence_dirs[index]
        metadata = json.loads(
            (sequence_dir / "metadata.json").read_text(encoding="utf-8")
        )
        intrinsics = [np.asarray(value, dtype=np.float64) for value in metadata["intrinsics"]]
        c2ws = np.asarray(
            trusted_pickle_load(
                sequence_dir / "calibrate.pkl", trusted=self.config.trusted_pickle
            ),
            dtype=np.float64,
        )
        if c2ws.shape != (len(intrinsics), 4, 4):
            raise ValueError(
                f"EMPM calibration shape mismatch in {sequence_dir}: {c2ws.shape}"
            )
        frame_count = int(metadata["frame_num"])
        frame_index = self.config.frame_index
        if frame_index < 0:
            frame_index += frame_count
        if frame_index < 0 or frame_index >= frame_count:
            raise IndexError(
                f"EMPM frame {frame_index} out of range for {sequence_dir}"
            )

        rng = np.random.default_rng(self.config.seed + index)
        input_indices, target_indices = select_views(
            len(intrinsics),
            self.config.num_input_views,
            self.config.num_target_views,
            target_has_input=self.config.target_has_input,
            rng=rng,
        )
        input_images, input_intr, input_depth = _prepare_empm_views(
            sequence_dir,
            frame_index,
            input_indices,
            intrinsics,
            self.config.image,
        )
        test_images, test_intr, test_depth = _prepare_empm_views(
            sequence_dir,
            frame_index,
            target_indices,
            intrinsics,
            self.config.image,
        )

        rollout_path = sequence_dir / self.config.rollout_filename
        rollout, has_trajectory = load_rollout(
            rollout_path,
            trusted_pickle=self.config.trusted_pickle,
            fps=float(metadata.get("fps", 30.0)),
            max_frames=self.config.max_rollout_frames,
        )
        physical_class, e_norm, nu_norm, physics, has_physics = physics_targets(
            None, None, None
        )
        camera_names = [
            str(value) for value in metadata.get("serial_numbers", range(len(intrinsics)))
        ]
        sample = make_sample(
            dataset_name=self.source_name,
            sample_id=sequence_dir.name,
            sequence_id=sequence_dir.name,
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
            input_depth_m=input_depth,
            test_depth_m=test_depth,
            camera_names=camera_names,
            input_camera_idx=input_indices,
            test_camera_idx=target_indices,
        )
        if has_trajectory:
            sample["scene"] = empm_scene(rollout, *seen_around(sequence_dir, frame_index, c2ws), self.config.scene,
                                         self.config.scene.hidden_hand.get(sequence_dir.name, ()))
        validate_unified_sample(sample)
        return sample


def seen_around(sequence_dir: Path, frame_index: int, c2ws: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """What the depth cameras of one frame saw besides the object: points (P, 3) on the hands with
    their unit view directions, and points (Q, 3) on everything else."""
    points, views, rest = [], [], []
    with np.load(sequence_dir / "pcd" / f"{frame_index}.npz") as cloud:
        for camera, (places, measured) in enumerate(zip(cloud["points"], cloud["masks"])):
            names = json.loads((sequence_dir / "mask" / f"mask_info_{camera}.json").read_text(encoding="utf-8"))
            read = lambda index: np.asarray(Image.open(sequence_dir / "mask" / str(camera) / index / f"{frame_index}.png").convert("L")) > 0
            hand, other = np.zeros(measured.shape, bool), np.zeros(measured.shape, bool)
            for index, name in names.items():
                target = hand if name == "hand" else other
                target |= read(index)
            points.append(places[hand & ~other & measured.astype(bool)])
            views.append(points[-1] - np.asarray(c2ws[camera])[:3, 3])
            rest.append(places[~hand & ~other & measured.astype(bool)])
    points, views, rest = (torch.from_numpy(np.concatenate(part)).float() for part in (points, views, rest))
    return points, torch.nn.functional.normalize(views, dim=-1), rest


def table_height(rest: torch.Tensor, points: torch.Tensor, margin_m: float = 0.1) -> float:
    """Height of the table around the object, whose world axes put it near 0: the median of what was seen there."""
    low, high = points[:, :2].amin(0) - margin_m, points[:, :2].amax(0) + margin_m
    near = ((rest[:, :2] > low) & (rest[:, :2] < high)).all(-1) & (rest[:, 2].abs() < 0.06)
    if near.sum() < 100:
        raise ValueError("No table was seen around the object")
    return rest[near, 2].median().item()


def separate_hands(seen: torch.Tensor, cell_m: float = 0.01) -> list[torch.Tensor]:
    """The hands in a cloud of points: pieces with a gap of more than a cell between them, without stray readings."""
    cells, counts = torch.unique((seen / cell_m).round().long(), dim=0, return_counts=True)
    cells = cells[counts >= 10]
    near = torch.cdist(cells.float(), cells.float(), p=torch.inf) <= 1.5
    piece = torch.from_numpy(connected_components(near.numpy(), directed=False)[1])
    hands = [cells[piece == index].float() * cell_m for index in piece.unique() if (piece == index).sum() >= 20]
    if not hands:
        raise ValueError("No hand was seen")
    return hands


def rigid_motion(tracks: torch.Tensor, weight: torch.Tensor, tolerance_m: float = 0.005) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotation (T, 3, 3) and position (T, 3) of the point that starts at the returned origin, from tracks (T, H, 3).

    Tracks that do not move rigidly with the others lose their say.
    """
    share = weight / weight.sum()
    for _ in range(10):
        origin, now = share @ tracks[0], torch.einsum("h,thc->tc", share, tracks)
        u, _, vt = torch.linalg.svd(torch.einsum("h,hi,thj->tij", share, tracks[0] - origin, tracks - now[:, None]))
        flip = torch.eye(3).repeat(len(tracks), 1, 1)
        flip[:, 2, 2] = torch.linalg.det(vt.mT @ u.mT).sign()
        turn = vt.mT @ flip @ u.mT
        error = (torch.einsum("tij,hj->thi", turn, tracks[0] - origin) + now[:, None] - tracks).norm(dim=-1).mean(0)
        share = weight / (1 + (error / tolerance_m) ** 2)
        share = share / share.sum()
    return turn, now, origin


def outward_directions(count: int = 64) -> torch.Tensor:
    """Unit vectors spread evenly over the sphere."""
    index = torch.arange(count) + 0.5
    height, angle = 1 - 2 * index / count, index * torch.pi * (1 + 5**0.5)
    ring = (1 - height**2).sqrt()
    return torch.stack((ring * angle.cos(), ring * angle.sin(), height), 1)


def hand_pieces(seen: torch.Tensor, views: torch.Tensor, config: EMPMSceneConfig, hidden: Sequence[Sequence[float]]) -> list[torch.Tensor]:
    """Points that span each piece of the hands: the skin of one cell and what lies a finger behind it."""
    _, inverse, counts = torch.unique((seen / config.hand_piece_m).floor().long(), dim=0, return_inverse=True, return_counts=True)
    behind = seen + config.hand_thickness_m * views
    pieces = [torch.cat((seen[inverse == index], behind[inverse == index])) for index in (counts >= 60).nonzero()[:, 0]]  # not stray readings
    ball = outward_directions() * config.hand_thickness_m / 2
    return pieces + [torch.tensor([float(v) for v in place]) + ball for place in hidden]


def outside_the_object(planes: torch.Tensor, origin: torch.Tensor, points: torch.Tensor, gap_m: float) -> torch.Tensor:
    """Planes (K, 4) of a piece of a hand, moved in until no object point (N, 3) is nearer than ``gap_m``.

    A piece spans what lies between and behind the skin that was seen. Next to the object that is too much:
    a hand and an object are never in the same place, and the cameras measured how far apart they are.
    """
    beyond = (points - origin) @ planes[:, :3].T
    distance, limiting = (beyond - planes[:, 3]).max(1)
    near = distance < gap_m
    allowed = torch.full_like(planes[:, 3], torch.inf).scatter_reduce(0, limiting[near], beyond[near].gather(1, limiting[near][:, None])[:, 0] - gap_m, "amin")
    return torch.cat((planes[:, :3], planes[:, 3].minimum(allowed)[:, None]), 1)


def empm_scene(
    rollout: dict[str, Any], seen: torch.Tensor, views: torch.Tensor, rest: torch.Tensor, config: EMPMSceneConfig = EMPMSceneConfig(),
    hidden: Sequence[Sequence[float]] = (),
) -> dict[str, torch.Tensor]:
    """The hands as rigid pieces over a table. ``seen``, ``views`` and ``rest`` come from ``seen_around``."""
    points, tracks = rollout["object_points_m"][0], rollout["controller_points_m"]
    table = table_height(rest, points)
    hands = separate_hands(seen)
    owner = torch.stack([torch.cdist(tracks[0], hand).amin(1) for hand in hands]).argmin(0)
    directions = outward_directions()
    rotations, positions, planes = [], [], []
    pieces = hand_pieces(seen, views, config, hidden)
    for number, piece in enumerate(pieces):
        middle = piece.mean(0, keepdim=True)
        hand = torch.stack([torch.cdist(middle, hand).min() for hand in hands]).argmin()
        own = owner == hand
        near = torch.exp(-(torch.cdist(middle, tracks[0, own])[0] / 0.05) ** 2) + 1e-4  # fingers move by themselves
        turn, position, origin = rigid_motion(tracks[:, own], near)
        rotations.append(turn)
        positions.append(position)
        hull = torch.cat((directions, ((piece - origin) @ directions.T).quantile(0.98, 0)[:, None]), 1)
        skin = piece[:len(piece) // 2]  # the seen half; a finger marked by a person touches the object
        gap = torch.cdist(skin, points).min().item() if number < len(pieces) - len(hidden) else 0.0
        planes.append(outside_the_object(hull, origin, points, gap))
    return make_scene(
        rollout["timestamps_s"].diff(), config.gravity, plane=((0.0, 0.0, table), (0.0, 0.0, 1.0)),
        bodies=make_bodies(torch.stack(rotations, 1), torch.stack(positions, 1), torch.stack(planes)),
        underside_hidden=True, plane_friction=config.table_friction,
    )


def _prepare_empm_views(
    sequence_dir: Path,
    frame_index: int,
    camera_indices: Sequence[int],
    intrinsics: Sequence[np.ndarray],
    image_config: ImageTransformConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return prepare_views(
        [sequence_dir / "color" / str(i) / f"{frame_index}.png" for i in camera_indices],
        [intrinsics[i] for i in camera_indices],
        image_config,
        depth_paths=[
            sequence_dir / "depth" / str(i) / f"{frame_index}.npy"
            for i in camera_indices
        ],
    )
