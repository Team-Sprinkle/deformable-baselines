"""Translate prepared Deform360 tracks into inputs for native offline EMPM."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np


class Deform360EMPMInputs:
    def __init__(
        self,
        episodes_root: str,
        splits_root: str,
        start_at_contact: bool,
        contact_distance_m: float,
        contact_radius_cells: float,
        material: str,
        contact_model: str = "native_empm",
        support_y_m: float = -0.01,
    ):
        if contact_distance_m <= 0 or contact_radius_cells <= 0:
            raise ValueError("Deform360 contact distance and radius must be positive")
        if contact_model not in {"native_empm", "gated_jaw"}:
            raise ValueError(f"Unknown Deform360 contact model: {contact_model}")
        self.episodes_root = Path(episodes_root).resolve()
        self.splits_root = Path(splits_root).resolve()
        self.start_at_contact = start_at_contact
        self.contact_distance_m = contact_distance_m
        self.contact_radius_cells = contact_radius_cells
        self.material = material
        self.contact_model = contact_model
        self.support_y_m = support_y_m

    def prepare(
        self, destination: Path, cases: tuple[str, ...], max_samples: int | None
    ) -> list[dict]:
        episodes = {
            path.parent.relative_to(self.episodes_root).as_posix(): path.parent
            for path in sorted(self.episodes_root.glob("*/episode_*/rollout.npz"))
        }
        names = (cases or tuple(episodes))[:max_samples]
        if not names:
            raise FileNotFoundError(f"No prepared Deform360 episodes under {self.episodes_root}")
        if len(names) != len(set(names)):
            raise ValueError("Duplicate Deform360 cases")
        unknown = set(names) - episodes.keys()
        if unknown:
            raise ValueError(f"Unknown Deform360 episodes: {sorted(unknown)}")
        return [self._prepare_case(destination, name, episodes[name]) for name in names]

    def _prepare_case(self, destination: Path, episode_id: str, episode: Path) -> dict:
        import torch
        from joint_training.data.deform360_processed import parse_metric_camera_file
        from joint_training.empm_contacts import deform360_jaw_tracks

        metadata = json.loads((episode / "metadata.json").read_text())
        camera_metadata = json.loads((episode / "source_metadata.json").read_text())
        published_split = json.loads((self.splits_root / episode_id / "split.json").read_text())
        with np.load(episode / "rollout.npz", allow_pickle=False) as data:
            keys = (
                "object_points", "object_colors", "object_visibilities", "object_motions_valid",
                "controller_points", "surface_points", "interior_points",
            )
            tracks = {key: data[key] for key in keys}
        points, controllers = tracks["object_points"], tracks["controller_points"]
        frames = len(points)
        if controllers.shape[0] != frames or controllers.shape[1] not in (768, 1536):
            raise ValueError(f"Unexpected Deform360 controller shape: {controllers.shape}")
        if not np.isfinite(points).all() or not np.isfinite(controllers).all():
            raise ValueError(f"Non-finite tracks in {episode_id}")
        train_end = _local_train_end(published_split, frames, metadata["source_start_frame"])

        start = 0
        contact_found = None
        if self.start_at_contact:
            contact_found = False
            for frame in range(train_end - 1):
                distance_squared = _nearest_distance_squared(points[frame], controllers[frame])
                if distance_squared.min() <= self.contact_distance_m**2:
                    start = frame
                    contact_found = True
                    break

        jaws, _, gaps = deform360_jaw_tracks(
            torch.from_numpy(controllers[start:])[None], torch.from_numpy(points[start])[None]
        )
        tracks["controller_points"] = jaws[0].numpy()
        for key in keys[:4]:
            tracks[key] = np.ascontiguousarray(tracks[key][start:])

        cameras = parse_metric_camera_file(episode / "metric_params_refined_undistorted.txt")
        names = camera_metadata["cameras"]
        calibration = np.stack([cameras[name]["c2w"] for name in names])
        native_metadata = {
            "intrinsics": [cameras[name]["intrinsics"].tolist() for name in names],
            "WH": camera_metadata["WH"],
            "fps": metadata["fps"],
        }
        split = {
            "frame_len": frames - start,
            "train": [0, train_end - start],
            "test": [train_end - start, frames - start],
        }
        # The prefix keeps upstream's scene initialization valid. The runtime
        # adapter replaces its hand count with the actual number of jaw tracks.
        case_name = "single_deform360_" + episode_id.replace("/", "_")
        folder = destination / case_name
        folder.mkdir(parents=True, exist_ok=True)
        for name, payload in (("final_data.pkl", tracks), ("calibrate.pkl", calibration)):
            with (folder / name).open("wb") as handle:
                pickle.dump(payload, handle, protocol=4)
        np.save(folder / "jaw_taxels_source.npy", controllers[start:], allow_pickle=False)
        native_contact = {
            "episode_id": episode_id,
            "source_frame_start": metadata["source_start_frame"] + start,
            "published_split": published_split,
            "contact_start_found": contact_found,
            "contact_model": self.contact_model,
            "contact_distance_m": self.contact_distance_m,
            "contact_radius_cells": self.contact_radius_cells,
            "initial_jaw_distance_m": gaps[0].tolist(),
            "support_y_m": self.support_y_m,
            "material": self.material,
        }
        for name, payload in (
            ("metadata.json", native_metadata), ("split.json", split),
            ("deform360_contact.json", native_contact),
        ):
            (folder / name).write_text(json.dumps(payload, indent=2) + "\n")
        print(
            f"{episode_id}: {jaws.shape[2]} jaws, source frame {native_contact['source_frame_start']}, "
            f"{split['train'][1]} train frames of {split['frame_len']}, "
            f"{native_contact['contact_model']} contact", flush=True,
        )
        if contact_found is False:
            print(f"{episode_id}: no close jaw contact in the train split; using the published start", flush=True)
        return {"case_name": case_name}


def _nearest_distance_squared(points: np.ndarray, probes: np.ndarray) -> np.ndarray:
    distances = np.empty(len(probes), dtype=points.dtype)
    chunk_size = 128
    for start in range(0, len(probes), chunk_size):
        stop = start + chunk_size
        offsets = probes[start:stop, None, :] - points[None, :, :]
        distances[start:stop] = np.einsum("ijk,ijk->ij", offsets, offsets).min(axis=1)
    return distances


def _local_train_end(split: dict, frames: int, source_start: int) -> int:
    """Accept either source-frame or clip-relative published split indices."""
    offset = 0 if split["test"][1] == frames else source_start
    train_start, train_end = (int(index) - offset for index in split["train"])
    test_start, test_end = (int(index) - offset for index in split["test"])
    if train_start != 0 or test_start != train_end or test_end != frames or not 2 <= train_end < frames:
        raise ValueError(f"Split {split} does not align with the prepared {frames} frames")
    return train_end


def install_deform360_contacts(trainer_class) -> None:
    """Adapt the observed gripper input while retaining the native MPM kernels."""
    import torch
    import warp as wp
    from phys_sim.engine import trainer_warp_mpm as native
    from joint_training.empm_contacts import deform360_jaw_taxels, deform360_table_point, jaw_contact_mask

    init_offline = trainer_class.init_offline
    initialize_mpm = trainer_class.initialize_mpm
    initial_param_guess = native.initial_param_guess

    def guess(name=""):
        folder = Path(native.cfg.data_path).parent
        material = json.loads((folder / "deform360_contact.json").read_text())["material"]
        return {**initial_param_guess(name), "type": material}

    def init(self, data_path, *args, **kwargs):
        folder = Path(data_path).parent
        contact = json.loads((folder / "deform360_contact.json").read_text())
        native.cfg.FPS = json.loads((folder / "metadata.json").read_text())["fps"]
        native.cfg.overlay_path = None
        init_offline(self, data_path, *args, **kwargs)
        self.deform360_contact = contact
        taxels = torch.as_tensor(
            np.load(folder / "jaw_taxels_source.npy", allow_pickle=False), device=self.ctrl_points.device
        )
        self.deform360_jaw_taxels = deform360_jaw_taxels(
            native.transform_points(taxels.reshape(-1, 3)).reshape_as(taxels)
        )
        native_box_half_width = self.ctrl_param["csize"][0]
        self.n_ctrl_parts = self.ctrl_points.shape[1]
        jaw_points = self.ctrl_points[0]
        if contact.get("contact_model", "native_empm") == "native_empm":
            gap, nearest = torch.cdist(jaw_points, self.obj_points[0]).min(dim=1)
            initial_gap = contact.get("initial_jaw_distance_m")
            gap_m = gap * 5.0 if initial_gap is None else jaw_points.new_tensor(initial_gap)
            close = gap_m <= contact["contact_distance_m"]
            anchors = torch.where(close[:, None], self.obj_points[0, nearest], jaw_points)
            box_half_width = native_box_half_width
        else:
            anchors = jaw_points
            box_half_width = 0.0
        self.ctrl_param = {
            "ctrl_index": list(range(self.n_ctrl_parts)),
            "handler_pos": anchors.cpu().numpy(),
            "vscale": [[100.0] * 3 for _ in range(self.n_ctrl_parts)],
            "csize": [box_half_width] * self.n_ctrl_parts,
        }

    def initialize(self, parameters, diff_sim=False, update_ctrl=False):
        # The same constitutive model is used by native fitting and inference.
        mpm = initialize_mpm(
            self, {**parameters, "type": self.deform360_contact["material"]},
            diff_sim=diff_sim, update_ctrl=update_ctrl,
        )
        # The Deform360 tabletop is in XZ. Retain the measured initial points
        # instead of the original trainer's optional Z-floor penetration lift.
        initial = self.obj_points[0].detach().contiguous()
        mpm.x_t.copy_(initial)
        wp.copy(mpm.mpm_state.particle_x, wp.from_torch(initial, dtype=wp.vec3))
        gravity = (0.0, -(sum(value**2 for value in mpm.gravity) ** 0.5), 0.0)
        mpm.mpm_model.gravitational_accelaration = wp.vec3(*gravity)
        table = mpm.mpm_solver.collider_params[0]
        table.normal = wp.vec3(0.0, 1.0, 0.0)
        table.point = wp.vec3(*deform360_table_point(
            self.deform360_contact.get("support_y_m", -0.01), 5.0, mpm.grid_lim / mpm.grid_size
        ))
        if not update_ctrl:
            return mpm
        frame_callback = mpm.frame_callback
        solver = mpm.mpm_solver
        step = solver.p2g2p_differentiable
        frame = None
        update_contact = False
        threshold = self.deform360_contact["contact_distance_m"] / 5.0
        if self.deform360_contact.get("contact_model", "native_empm") == "native_empm":
            half_widths = self.ctrl_param["csize"]
        else:
            radius = self.deform360_contact["contact_radius_cells"] * mpm.grid_lim / mpm.grid_size
            half_widths = [radius] * self.n_ctrl_parts

        def set_frame(simulator, index):
            nonlocal frame, update_contact
            frame_callback(simulator, index)
            if index != frame:
                frame = index
                update_contact = True

        def step_with_contact(model, state, next_state, dt, device="cuda:0"):
            nonlocal update_contact
            if update_contact:
                with torch.no_grad():
                    positions = wp.to_torch(state.particle_x)[None]
                    taxels = self.deform360_jaw_taxels[frame][None]
                    active = jaw_contact_mask(taxels, positions, threshold)[0].tolist()
                    for i, width in enumerate(half_widths, start=1):
                        solver.collider_params[i].size = wp.vec3(width if active[i - 1] else 0.0)
                update_contact = False
            return step(model, state, next_state, dt, device=device)

        mpm.frame_callback = set_frame
        solver.p2g2p_differentiable = step_with_contact
        return mpm

    trainer_class.init_offline = init
    trainer_class.initialize_mpm = initialize
    native.initial_param_guess = guess
