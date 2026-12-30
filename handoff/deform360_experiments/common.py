"""Clips, materials and one simulation, shared by the scripts of this folder. They run inside the Docker image (run.sh)."""
import gc, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE, REPO = Path(__file__).resolve().parent, Path("/workspace/repo")
DATA = Path(os.environ.get("DEFORMABLE_DATA_ROOT", "/home/ubuntu/data/deformable-baselines"))
OUT = REPO / "outputs/deform360_experiments"
VIDEOS = DATA / "deform360_index/files/processed"  # camera and touch videos of every clip
sys.path.insert(0, str(REPO / "scripts/joint_training"))
from fit_scene_material import load as load_clip  # noqa: E402
from joint_training import postprocess, scene_mpm  # noqa: E402
from joint_training.empm_simulator import EMPMSimulatorConfig  # noqa: E402

CLIPS = json.loads((HERE / "data/clips.json").read_text())
ROOTS = {"selected9": DATA / "deform360_prepared_select/processed", "fresh12": REPO / "outputs/deform360_fresh12/processed", "random100": REPO / "outputs/deform360_random100/processed", "new": REPO / "outputs/deform360_new/processed"}
SOLVERS = {"previous": {"total_lagrangian": False}, "tlmpm": {"total_lagrangian": True}}  # said for both, whatever the default is
SHARED = dict(E_mpa=0.015, nu=0.3, density_kg_m3=500.0, table_friction=1.0, kept_bend=1.0)  # one material for all of the 100


def select(what):
    """Clips by the name of their set (``21``, ``100``, or your own), or by the start of OBJECT/episode_N, separated by commas."""
    if what in {c["set"] for c in CLIPS}:
        return [c for c in CLIPS if c["set"] == what and c["usable"]]
    found = [c for c in CLIPS if c["usable"] and any(c["clip"].startswith(w) for w in what.split(","))]
    if not found:
        raise SystemExit(f"no usable clip or set in data/clips.json is called {what}")
    return found


def folder(clip):
    return ROOTS[clip["prepared_in"]] / clip["clip"]


def load(clip, hands="markers"):
    """Points (1, T, N, 3), which are valid (1, T, N), and the scene. Without markers or touch it says so."""
    rig = dict(pads_from="recorded", touch_from="none") if hands == "recorded" else dict(pads_from="markers", video_roots=(str(VIDEOS),), touch_from="tactile" if clip["touch"] else "none")
    return load_clip(folder(clip), **rig)


def load_empm(name):
    """The same of an EMPM clip. No markers and no touch exist there."""
    import pickle
    from joint_training.data.common import load_rollout
    from joint_training.data.empm import EMPMSceneConfig, empm_scene, seen_around
    rig = EMPMSceneConfig(**yaml.safe_load((REPO / "configs/joint_training/hydra/scene/empm.yaml").read_text()))
    place = DATA / "empm/native-work.aKZSny/ours/data/different_types" / name
    recorded, _ = load_rollout(place / "final_data.pkl", trusted_pickle=True, fps=30.0)
    recorded = {key: value for key, value in recorded.items() if torch.is_tensor(value)}
    valid = (recorded["point_visibility"].bool() & recorded["motion_valid"].bool()).cuda()[None]
    cameras = np.asarray(pickle.loads((place / "calibrate.pkl").read_bytes()))
    scene = empm_scene(recorded, *seen_around(place, 0, cameras), rig, rig.hidden_hand.get(name, ()))
    return recorded["object_points_m"].cuda()[None], valid, {key: value[None].cuda() for key, value in scene.items()}


def materials(name):
    """{clip: material}. A JSON of data/, or a YAML of configs/joint_training/hydra/materials/, or ``shared``."""
    if name == "shared":
        return {}
    if name.endswith(".json"):
        return json.loads((HERE / "data" / name).read_text())
    return yaml.safe_load((REPO / "configs/joint_training/hydra/materials" / name).read_text())["deform360"]


def simulate(points, valid, scene, rows, solver="tlmpm", frames=None, **config):
    """Motion (B, T, N, 3) of one clip with B materials at once. Fewer at a time when the GPU runs out of memory."""
    out, todo, size, frames = [], list(rows), 12, frames or points.shape[1]
    many = lambda value, n: value.expand(n, *value.shape[1:]).clone()
    ten = lambda key, default: torch.tensor([default if row.get(key) is None else float(row[key]) for row in part]).float().cuda()
    while todo:
        part, n = todo[:size], len(todo[:size])
        batch = {"dataset_name": ["deform360"] * n, "sequence_id": ["clip"] * n, "scene": {key: many(value, n) for key, value in scene.items()},
                 "rollout": {"object_points_m": many(points, n), "controller_points_m": many(points[:, :, :1], n), "point_visibility": many(valid, n), "motion_valid": many(valid, n)}}
        material = {"empm_E_mpa": ten("E_mpa", None), "empm_nu": ten("nu", 0.3), "empm_density": ten("density_kg_m3", None), "empm_yield_stress_pa": ten("yield_stress_pa", float("inf")),
                    "empm_viscosity_pa_s": ten("viscosity_pa_s", 0.0), "empm_table_friction": ten("table_friction", 1.0), "empm_kept_bend": ten("kept_bend", 1.0)}
        try:
            with torch.no_grad():
                out.append(EMPMSimulatorConfig(max_frames=frames, **SOLVERS[solver], **config).build().eval()(material, batch)["object_points_m"].cpu())
            todo = todo[n:]
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            if "allocate" not in str(error) or size == 1:
                raise
            size = max(size // 2, 1)
        batch = material = None
        gc.collect()
        torch.cuda.empty_cache()
    return torch.cat(out).cuda()


def score(motion, points, valid):
    """Mean distance in mm to the recorded points, over the first and the second half of the clip, and whether it blew up."""
    truth, ok, frames = points[0], valid[0].bool(), points.shape[1]
    have = len(motion)
    apart = (motion - truth[:have]).norm(dim=-1) * 1e3
    first = float(apart[1:frames // 2][ok[1:frames // 2]].mean())
    second = float(apart[frames // 2:][ok[frames // 2:have]].mean()) if have > frames // 2 else float("nan")
    step = (motion[1:] - motion[:-1]).norm(dim=-1).max()
    return dict(first_mm=round(first, 2), second_mm=round(second, 2), blew_up=not float(step) < 0.15)
