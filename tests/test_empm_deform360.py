import json
import pickle

import numpy as np

from joint_training.empm_deform360 import Deform360EMPMInputs
from joint_training.engine import ModuleFactory, compose_cfg


def test_deform360_empm_preserves_split_after_approach_crop(tmp_path):
    episodes = tmp_path / "prepared"
    splits = tmp_path / "processed"
    episode_id = "001-object/episode_0"
    episode = episodes / episode_id
    episode.mkdir(parents=True)
    split = splits / episode_id
    split.mkdir(parents=True)
    (split / "split.json").write_text(json.dumps({"train": [74, 78], "test": [78, 80]}))
    (episode / "metadata.json").write_text(json.dumps({"source_start_frame": 74, "fps": 30}))
    (episode / "source_metadata.json").write_text(json.dumps({"cameras": ["cam"], "WH": [640, 480]}))
    (episode / "metric_params_refined_undistorted.txt").write_text(
        "1 PINHOLE 640 480 500 500 320 240 0 0 0 cam 1 0 0 0 0 0 0\n"
    )
    points = np.zeros((6, 2, 3), dtype=np.float32)
    points[..., 1] = [0.0, 0.02]
    gripper = np.zeros((6, 768, 3), dtype=np.float32)
    gripper[:2, :, 0] = 0.20
    gripper[2:, 0::2, 0] = 0.002
    gripper[2:, 1::2, 0] = 0.004
    valid = np.ones(points.shape[:2], dtype=bool)
    np.savez(
        episode / "rollout.npz", object_points=points, object_colors=points,
        object_visibilities=valid, object_motions_valid=valid, controller_points=gripper,
        surface_points=points[0, :0], interior_points=points[0, :0],
    )

    cfg = compose_cfg(
        config_name="empm_deform360_reference",
        overrides=[
            f"empm_native.input_adapter.episodes_root={episodes}",
            f"empm_native.input_adapter.splits_root={splits}",
        ],
    )
    trainer = ModuleFactory(cfg).create_trainer()
    assert isinstance(trainer.input_adapter, Deform360EMPMInputs)
    destination = tmp_path / "native"
    experiment, = trainer.input_adapter.prepare(destination, (episode_id,), 1)
    output = destination / experiment["case_name"]
    assert json.loads((output / "split.json").read_text()) == {
        "frame_len": 6, "train": [0, 4], "test": [4, 6]
    }
    assert np.load(output / "jaw_taxels_source.npy", allow_pickle=False).shape == (6, 768, 3)

    trainer.input_adapter.start_at_contact = True
    trainer.input_adapter.prepare(destination, (episode_id,), 1)
    assert json.loads((output / "split.json").read_text()) == {
        "frame_len": 4, "train": [0, 2], "test": [2, 4]
    }
    contact = json.loads((output / "deform360_contact.json").read_text())
    assert contact["source_frame_start"] == 76
    assert contact["contact_start_found"] is True
    assert contact["contact_model"] == "native_empm"
    with (output / "final_data.pkl").open("rb") as handle:
        tracks = pickle.load(handle)
    np.testing.assert_array_equal(tracks["object_points"], points[2:])
    np.testing.assert_array_equal(tracks["controller_points"], gripper[2:, :2])

    trainer.input_adapter.contact_distance_m = 0.0001
    experiment, = trainer.input_adapter.prepare(destination, (episode_id,), 1)
    contact = json.loads((destination / experiment["case_name"] / "deform360_contact.json").read_text())
    assert contact["source_frame_start"] == 74
    assert contact["contact_start_found"] is False
    assert contact["contact_model"] == "native_empm"
