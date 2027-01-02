"""What a training on Deform360 learned: errors in mm, how far E varies, and a map of E over the photos.

For every checkpoint, in the frames it was trained on and in those that follow. The settings of a training are read
from its checkpoint. One E for the whole object, that from which every training starts, is there to compare with.

Writes ``scores.json`` and ``E_map.png`` to ``--output``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from joint_training.data.mixture import unified_collate
from joint_training.engine import ModuleFactory
from joint_training.trainer import move_batch_to_device


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="[NAME=]PATH", help="may be given several times")
    parser.add_argument("--after", type=int, default=20, help="frames to score after the trained ones")
    parser.add_argument("--output", type=Path, default=Path("outputs/score_overfit"))
    return parser.parse_args()


def with_frames(config: dict, frames: int):
    """The settings of a training for clips of another length, one object at a time."""
    cfg = OmegaConf.create(config)
    cfg.rollout_frames = cfg.mpm.config.max_frames = frames
    for name in cfg.datasets:
        cfg.datasets[name].num_dynamic_frames = cfg.datasets[name].max_rollout_frames = frames
        cfg.dataloader.batch_sizes[name] = 1
    return cfg


def samples(cfg, frames: int, after: int):
    """For every object the clip it was trained on, and the same one with the frames that follow."""
    short, long = (next(iter(ModuleFactory(with_frames(cfg, count)).create_datasets().values())) for count in (frames, frames + after))
    for index in range(len(short)):
        trained = short[index]
        start = int(trained["dynamic"]["frame_indices"][0])
        long._highest_motion_window = lambda _, start=start: start  # not where the longer clip moves most
        yield tuple(move_batch_to_device(unified_collate([clip]), torch.device("cuda:0")) for clip in (trained, long[index]))


def surface(batch):
    return batch["rollout"]["initial_surface_mask"][0].bool()


def errors_mm(result, batch, frames: int) -> tuple[float, float]:
    """Mean distance to the recorded points, in the trained frames after the first and in those that follow."""
    rollout = batch["rollout"]
    truth = rollout["object_points_m"][0].float()
    seen = rollout["point_visibility"][0].bool() & rollout["motion_valid"][0].bool() & surface(batch)
    distance = (result["object_points_m"][0].float() - truth).norm(dim=-1) * 1e3
    parts = (slice(1, frames), slice(frames, None))
    return tuple(float(distance[part][seen[part]].mean()) if seen[part].any() else math.nan for part in parts)


def spread(E_pa: torch.Tensor) -> dict[str, float]:
    """How far E of the points (N,) varies. Its mean is taken in logarithms."""
    log = E_pa.log10()
    low, middle, high = (10 ** float(log.quantile(share)) / 1e3 for share in (0.05, 0.5, 0.95))
    return {
        "E_kpa_5_percent": low, "E_kpa_middle": middle, "E_kpa_95_percent": high,
        "percent_over_10x_mean": 100 * float((log > log.mean() + 1).float().mean()),
        "percent_under_0.1x_mean": 100 * float((log < log.mean() - 1).float().mean()),
    }


def photo(batch) -> dict[str, np.ndarray]:
    """The input photo that shows most of the object, and where its points lie in it."""
    points = batch["rollout"]["initial_surface_m"][0][surface(batch)].float()
    pose, lens = batch["metric"]["input_c2ws"][0].float(), batch["input_intr"][0].float()
    images = batch["input_images"][0, :, :3].float()
    size = images.shape[-1]
    local = (points[None] - pose[:, None, :3, 3]) @ pose[:, :3, :3]
    place = local[..., :2] / local[..., 2:].clamp_min(1e-6) * lens[:, None, :2] + lens[:, None, 2:]
    inside = ((place >= 0) & (place < size)).all(-1) & (local[..., 2] > 0)
    extent = [float(place[v][inside[v]].std(0).prod() * inside[v].float().mean() ** 2) if inside[v].sum() > 10 else 0.0 for v in range(len(pose))]
    best = int(np.argmax(extent))
    return {"image": images[best].cpu().numpy().transpose(1, 2, 0).clip(0, 1), "place": place[best].cpu().numpy(),
            "depth": local[best, :, 2].cpu().numpy()}


def draw(path: Path, photos: dict, fields: dict) -> None:
    """One row for each object: the photo, then log E of every point for each checkpoint, all in the same colours."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    norm, colours = Normalize(1, 4), plt.get_cmap("viridis")  # 10 kPa to 10 MPa
    names = list(fields)
    figure, axes = plt.subplots(len(photos), len(names) + 1, figsize=(3 * (len(names) + 1) + 1, 3.1 * len(photos)), squeeze=False)
    for row, (sequence, shot) in enumerate(photos.items()):
        size, order = shot["image"].shape[0], np.argsort(-shot["depth"])
        inside = shot["place"][((shot["place"] >= 0) & (shot["place"] < size)).all(1)]
        low, high = inside.min(0), inside.max(0)
        reach = min(max((high - low).max() / 2 + 10, 30), size / 2)
        middle = np.clip((low + high) / 2, reach, size - reach)
        for column, name in enumerate([None, *names]):
            axis = axes[row, column]
            axis.imshow(shot["image"] if name is None else 0.45 * shot["image"] + 0.55, interpolation="bicubic")
            axis.set(xticks=[], yticks=[], xlim=(middle[0] - reach, middle[0] + reach), ylim=(middle[1] + reach, middle[1] - reach))
            if row == 0:
                axis.set_title(name or "photo")
            if name is None:
                axis.set_ylabel(sequence.split("/")[0])
                continue
            log = fields[name][sequence]
            axis.scatter(*shot["place"][order].T, c=log[order], cmap=colours, norm=norm, s=5, linewidths=0)
            low_E, middle_E, high_E = (f"{10 ** value:,.0f}" for value in np.quantile(log, [0.05, 0.5, 0.95]))
            axis.text(0.02, 0.02, f"{middle_E} kPa ({low_E} to {high_E})", transform=axis.transAxes, fontsize=8,
                      bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 2})
    figure.tight_layout()
    bar = figure.colorbar(plt.cm.ScalarMappable(norm, colours), ax=axes, ticks=[1, 2, 3, 4], extend="both", shrink=0.6, pad=0.015)
    bar.ax.set_yticklabels(["10 kPa", "100 kPa", "1 MPa", "10 MPa"])
    bar.set_label("E, log scale; the text gives the middle and the range of 90% of the points")
    figure.savefig(path, dpi=120, bbox_inches="tight")


@torch.no_grad()
def main() -> None:
    options = arguments()
    options.output.mkdir(parents=True, exist_ok=True)
    scores, fields, photos, clips, clips_of = {}, {}, {}, None, None
    for given in options.checkpoint:
        name, _, path = given.rpartition("=")
        name = name or f"{Path(path).parent.name}/{Path(path).stem}"
        saved = torch.load(path, map_location="cpu", weights_only=False)
        frames = int(saved["config"]["rollout_frames"])
        if clips_of != (saved["config"]["datasets"], frames):
            clips, clips_of = list(samples(saved["config"], frames, options.after)), (saved["config"]["datasets"], frames)
        model = ModuleFactory(with_frames(saved["config"], frames + options.after)).create_trainer().model.eval()
        simulator = model.mpm.gaussian
        if simulator is None or simulator.config.gaussian_initialization != "observed_surface":
            raise ValueError("Scoring needs a training that starts from the observed surface")
        if simulator.config.cache_particle_selection:
            # Training gave every point its pixel at the first step and kept it. The untrained network chooses alike.
            for trained, _ in clips:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model.backend(trained)
                    simulator({**out, **model.mpm.material(out, trained)}, trained)
        unknown = model.load_state_dict(saved["model"], strict=False).unexpected_keys
        if unknown:
            raise ValueError(f"{path} does not fit its own settings: {unknown[:3]}")
        scores[name], fields[name] = {}, {}
        for _, clip in clips:
            sequence = clip["sequence_id"][0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.backend(clip)
                material = model.mpm.material(out, clip)
                result = simulator({**out, **material}, clip)
                if sequence not in scores.setdefault("one E", {}):
                    E = material["empm_E_mpa"].float()
                    start = E if model.mpm.dataset_material else torch.full_like(E, simulator.config.E_mpa_bias)
                    plain = simulator({**out, **{key: value for key, value in material.items() if not key.endswith("_per_gaussian")}, "empm_E_mpa": start}, clip)
                    trained_mm, after_mm = errors_mm(plain, clip, frames)
                    scores["one E"][sequence] = {"trained_mm": trained_mm, "after_mm": after_mm}
            used = surface(clip)
            E = result["E_points_pa"][0][used] if "E_points_pa" in result else result["E_pa"][:1].expand(int(used.sum()))
            trained_mm, after_mm = errors_mm(result, clip, frames)
            scores[name][sequence] = {"trained_mm": trained_mm, "after_mm": after_mm, **spread(E.float())}
            fields[name][sequence] = (E.float().log10() - 3).cpu().numpy()
            if sequence not in photos:
                photos[sequence] = photo(clip)
        del model, simulator
        torch.cuda.empty_cache()
    for name, objects in scores.items():
        for sequence, values in objects.items():
            print(name, sequence, " ".join(f"{key} {value:.2f}" for key, value in values.items()), flush=True)
        mean = {key: float(np.nanmean([values[key] for values in objects.values()])) for key in ("trained_mm", "after_mm")}
        print(f"{name} MEAN: {mean['trained_mm']:.2f} mm in the trained frames, {mean['after_mm']:.2f} mm in the next {options.after}", flush=True)
    (options.output / "scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    draw(options.output / "E_map.png", photos, fields)


if __name__ == "__main__":
    main()
