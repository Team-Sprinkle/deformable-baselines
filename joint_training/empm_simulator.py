"""Differentiable adapter from unified PhysGM output to EMPM MPM.

The simulator reads particles, material and ``batch["scene"]``. How a dataset
recorded gravity, time, tables, grippers or hands is settled in ``data/``.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .data.common import transform_points
from .observed_geometry import observed_gaussian_seeds, observed_surface_gaussian_indices
from .postprocess import Postprocess, shared, spread
from .scene_mpm import Scene, SceneMPMConfig, simulate


def _quaternion_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    quaternion = F.normalize(quaternion, dim=-1)
    w, x, y, z = quaternion.unbind(dim=-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*quaternion.shape[:-1], 3, 3)


@dataclass(frozen=True)
class EMPMSimulatorConfig:
    """Settings shared by every dataset, in metres, seconds and pascals."""

    particle_source: str = "rollout"
    max_frames: int = 5
    max_particles: int = 4096
    dx_m: float = 0.01
    density: float = 2000.0
    cfl: float = 0.45
    domain_margin_m: float = 0.08
    segment_substeps: int = 32
    fill_spacing_m: float | None = 0.0025
    thin_fill_spacing_m: float | None = None
    thin_below_m: float = 0.025
    # Let the first frame carry its own weight (equilibrium.py). Off: thin objects have no definite answer, so that the
    # same clip moved a little differently in every run, and it gained next to nothing over 21 clips.
    start_in_equilibrium: bool = False
    # Particles keep the grid nodes of the first frame (reference_mpm.py): no tearing, no merging. Off: the grid moves along.
    total_lagrangian: bool = True
    # With it, parts of the object that were apart in the first frame and meet later push each other. No effect without it.
    self_contact: bool = True
    # With total_lagrangian, take steps as long as the shape of each frame allows, instead of those of cfl.
    measured_step: bool = True
    # What touches a gripper or hand moves with it ("follow"), or, only with total_lagrangian, is pushed out and held by friction ("push").
    body_contact: str = "follow"
    body_friction: float = 1.0
    material_parameterization: str = "empm_E_nu"
    E_mpa_bias: float = 0.2
    E_mpa_min: float = 1e-3
    E_mpa_max: float = 40.0
    nu_bias: float = 0.3
    nu_min: float = 0.01
    nu_max: float = 0.45
    material_hidden_dim: int = 32
    # Predict E or nu for every point of the object from the image at its pixel, not one for the whole object.
    E_per_point: bool = False
    nu_per_point: bool = False
    # Points about this far apart share the E and nu predicted for them, whatever the loss. The simulation resolves
    # no less than a cell. How much they may differ beyond that is up to MaterialRegularityLoss.
    material_share_m: float = 0.01
    pixel_feature_dim: int = 128  # of PhysGM's dense head
    align_gaussians_to_observation: bool = True
    gaussian_initialization: str = "physgm"
    observed_depth_match_radius_px: float = 3.0
    covariance_epsilon: float = 1e-6
    alignment_quantile: float = 0.95
    alignment_min_radius_m: float = 1e-4
    alignment_scale_min: float = 0.01
    alignment_scale_max: float = 100.0
    opacity_selection: str = "topk"
    cache_particle_selection: bool = False

    def build(self) -> "EMPMDifferentiableSimulator":
        return EMPMDifferentiableSimulator(self)

    def scene_mpm(self) -> SceneMPMConfig:
        return SceneMPMConfig(
            dx=self.dx_m, density=self.density, particle_volume_m3=(self.fill_spacing_m or 0.0025) ** 3, cfl=self.cfl, margin_m=self.domain_margin_m, segment_substeps=self.segment_substeps,
            start_in_equilibrium=self.start_in_equilibrium, total_lagrangian=self.total_lagrangian, self_contact=self.self_contact, measured_step=self.measured_step,
            body_contact=self.body_contact, body_friction=self.body_friction,
        )

    def validate(self) -> None:
        if self.particle_source not in {"rollout", "gaussians"}:
            raise ValueError("particle_source must be 'rollout' or 'gaussians'")
        if self.material_parameterization != "empm_E_nu":
            raise ValueError("material_parameterization must be 'empm_E_nu'")
        if self.max_frames < 2 or self.max_particles <= 0:
            raise ValueError("MPM frame and particle counts must be positive")
        if self.fill_spacing_m is not None and self.fill_spacing_m <= 0:
            raise ValueError("Fill spacing must be positive or null")
        if self.thin_below_m <= 0 or (self.thin_fill_spacing_m is not None and self.thin_fill_spacing_m <= 0):
            raise ValueError("Thin-part fill settings must be positive")
        if not 0 < self.alignment_quantile <= 1:
            raise ValueError("alignment_quantile must be in (0,1]")
        if self.opacity_selection not in {"topk", "first"}:
            raise ValueError("opacity_selection must be 'topk' or 'first'")
        if self.gaussian_initialization not in {"physgm", "observed_depth", "observed_surface"}:
            raise ValueError("Unknown Gaussian initialization")
        if self.observed_depth_match_radius_px <= 0:
            raise ValueError("Observed-depth match radius must be positive")
        if self.covariance_epsilon <= 0:
            raise ValueError("Covariance epsilon must be positive")
        if not self.nu_min < self.nu_max < 0.5:
            raise ValueError("Poisson-ratio bounds must be ordered below 0.5")
        if not 0 < self.E_mpa_min < self.E_mpa_max:
            raise ValueError("EMPM E bounds must be positive and ordered")
        if self.material_share_m <= 0:
            raise ValueError("material_share_m must be positive")
        if self.material_hidden_dim <= 0:
            raise ValueError("material_hidden_dim must be positive")
        if not self.alignment_scale_min <= self.alignment_scale_max:
            raise ValueError("Alignment scale bounds are inverted")
        self._validate_solver()

    def _validate_solver(self) -> None:
        self.scene_mpm()


def bounded_E_mpa(raw: torch.Tensor, config) -> torch.Tensor:
    """E for an unbounded network value; zero gives ``E_mpa_bias``.

    Stiffness spans decades, so equal changes of ``raw`` are about equal ratios of E.
    The gradient fades near the limits but never vanishes, so E can come back.
    """
    low, high = math.log(config.E_mpa_min), math.log(config.E_mpa_max)
    start = (math.log(config.E_mpa_bias) - low) / (high - low)
    return (low + (high - low) * torch.sigmoid(raw + math.log(start / (1 - start)))).exp()


def bounded_nu(raw: torch.Tensor, config) -> torch.Tensor:
    """nu for an unbounded network value; zero gives ``nu_bias``. The gradient never vanishes, as with E."""
    start = (config.nu_bias - config.nu_min) / (config.nu_max - config.nu_min)
    return config.nu_min + (config.nu_max - config.nu_min) * torch.sigmoid(raw + math.log(start / (1 - start)))


class EMPMMaterialHead(nn.Module):
    """Predict image-conditioned residuals around EMPM's safe defaults."""

    def __init__(self, config: EMPMSimulatorConfig, *, fixed_nu: float | None = None):
        super().__init__()
        self.config = config
        if fixed_nu is not None and not config.nu_min <= fixed_nu <= config.nu_max:
            raise ValueError("fixed_nu must be within the material bounds")
        self.fixed_nu = fixed_nu
        self.encoder = nn.Sequential(
            nn.Linear(16, config.material_hidden_dim),
            nn.SiLU(),
        )
        self.E_head = nn.Linear(config.material_hidden_dim, 1)
        self.nu_head = nn.Linear(config.material_hidden_dim, 1)
        nn.init.zeros_(self.E_head.weight)
        nn.init.zeros_(self.E_head.bias)
        nn.init.zeros_(self.nu_head.weight)
        nn.init.zeros_(self.nu_head.bias)
        if config.nu_per_point and fixed_nu is not None:
            raise ValueError("nu cannot be both fixed and predicted for every point")
        self.E_point_head = self._point_head(config) if config.E_per_point else None
        self.nu_point_head = self._point_head(config) if config.nu_per_point else None
        if fixed_nu is not None:
            self.nu_head.requires_grad_(False)

    @staticmethod
    def _point_head(config: EMPMSimulatorConfig) -> nn.Module:
        head = nn.Sequential(nn.LayerNorm(config.pixel_feature_dim), nn.Linear(config.pixel_feature_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        return head

    def forward(self, backend_output: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        e_feature = backend_output["E_mu"].float().reshape(-1, 1)
        nu_feature = backend_output["nu_mu"].float().reshape(-1, 1)
        material_feature = backend_output["phys_logits"].float().reshape(
            e_feature.shape[0], -1
        )
        if material_feature.shape[1] != 14:
            raise ValueError("EMPMMaterialHead expects 14 PhysGM material logits")
        hidden = self.encoder(
            torch.cat([e_feature, nu_feature, material_feature], dim=-1)
        )
        e_raw = self.E_head(hidden).squeeze(-1)
        e_mpa = bounded_E_mpa(e_raw, self.config)
        per_point = {}
        if self.E_point_head is not None or self.nu_point_head is not None:
            if "pixel_features" not in backend_output:
                raise KeyError("A material for every point needs the per-pixel features of the backend")
            pixels = backend_output["pixel_features"].float()
        if self.E_point_head is not None:
            per_point["empm_E_mpa_per_gaussian"] = bounded_E_mpa(
                e_raw[:, None] + self.E_point_head(pixels).squeeze(-1), self.config)
        if self.nu_point_head is not None:
            per_point["empm_nu_per_gaussian"] = bounded_nu(
                self.nu_head(hidden) + self.nu_point_head(pixels).squeeze(-1), self.config)
        e_base_mpa = torch.full_like(e_mpa, self.config.E_mpa_bias)
        e_delta = e_mpa - e_base_mpa
        if self.fixed_nu is None:
            nu_delta = self.nu_head(hidden).squeeze(-1)
            nu_base = torch.full_like(nu_delta, self.config.nu_bias)
            nu = (nu_base + nu_delta).clamp(self.config.nu_min, self.config.nu_max)
        else:
            nu_base = torch.full_like(e_delta, self.fixed_nu, dtype=torch.float32)
            nu_delta = torch.zeros_like(nu_base)
            nu = nu_base
        return {
            "empm_E_mpa": e_mpa,
            "empm_nu": nu,
            "E_base_mpa": e_base_mpa,
            "nu_base": nu_base,
            "E_delta_mpa": e_delta,
            "nu_delta": nu_delta,
            **per_point,
        }


class SequenceEMPMMaterial(nn.Module):
    """Fit a separate material pair for each observed sequence."""

    def __init__(
        self,
        config: EMPMSimulatorConfig,
        sequences: Sequence[Sequence[str]],
        fixed_nu: float | None,
    ):
        super().__init__()
        self.config = config
        if fixed_nu is not None and not config.nu_min <= fixed_nu <= config.nu_max:
            raise ValueError("fixed_nu must be within the material bounds")
        self.fixed_nu = fixed_nu
        names = [self._key(source, sequence) for source, sequence in sequences]
        if not names or len(set(names)) != len(names):
            raise ValueError("Direct EMPM needs unique trajectory sequence IDs")
        self.E_head = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(0.0)) for name in names
        })
        self.nu_head = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(config.nu_bias)) for name in names
        }) if fixed_nu is None else None

    @staticmethod
    def _key(source: str, sequence: str) -> str:
        # Parameter names remain stable across changes to dataset ordering.
        return (source + "\0" + sequence).encode().hex()

    def forward(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        names = [self._key(source, sequence) for source, sequence in zip(
            batch["dataset_name"], batch["sequence_id"], strict=True
        )]
        e = bounded_E_mpa(torch.stack([self.E_head[name] for name in names]), self.config)
        if self.nu_head is None:
            nu = torch.full_like(e, self.fixed_nu)
        else:
            nu = torch.stack([self.nu_head[name] for name in names]).clamp(
                self.config.nu_min, self.config.nu_max
            )
        e_base = torch.full_like(e, self.config.E_mpa_bias)
        nu_base = torch.full_like(nu, self.config.nu_bias if self.fixed_nu is None else self.fixed_nu)
        return {
            "empm_E_mpa": e, "empm_nu": nu,
            "E_base_mpa": e_base, "nu_base": nu_base,
            "E_delta_mpa": e - e_base, "nu_delta": nu - nu_base,
        }


class KnownEMPMMaterial(nn.Module):
    """Given material of every sequence, to test the simulator apart from the prediction of E.

    ``materials[dataset][sequence]`` names every value in ``VALUES``, so none is assumed silently.
    A null yield stress means that the material always springs back.
    """

    VALUES = ("E_mpa", "nu", "density_kg_m3", "yield_stress_pa", "viscosity_pa_s", "table_friction", "kept_bend")

    def __init__(self, config: EMPMSimulatorConfig, materials: Mapping[str, Mapping[str, Mapping[str, float | None]]]):
        super().__init__()
        self.materials = {(source, name): dict(value) for source, entries in materials.items() for name, value in entries.items()}
        for key, value in self.materials.items():
            if set(value) != set(self.VALUES):
                raise ValueError(f"{key} needs exactly {self.VALUES}, got {tuple(value)}")
            if value["yield_stress_pa"] is None:
                if value["viscosity_pa_s"]:
                    raise ValueError(f"The viscosity of {key} needs a yield stress, which may be 0")
                value["yield_stress_pa"], value["viscosity_pa_s"] = math.inf, 0.0
            if not config.E_mpa_min <= value["E_mpa"] <= config.E_mpa_max or not config.nu_min <= value["nu"] <= config.nu_max:
                raise ValueError(f"E or nu of {key} is outside the material bounds")
            if value["density_kg_m3"] <= 0 or min(value["yield_stress_pa"], value["viscosity_pa_s"], value["table_friction"]) < 0:
                raise ValueError(f"Density of {key} must be positive, yield stress, viscosity and friction not negative")
            if not 0 <= value["kept_bend"] <= 1:
                raise ValueError(f"The kept bend of {key} must lie between 0 and 1")

    def forward(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        keys = list(zip(batch["dataset_name"], batch["sequence_id"], strict=True))
        if missing := [key for key in keys if key not in self.materials]:
            raise KeyError(f"No known material for {missing}")
        device = batch["scene"]["intervals_s"].device
        e, nu, density, yield_stress, viscosity, table_friction, kept_bend = torch.tensor(
            [[self.materials[key][name] for name in self.VALUES] for key in keys], device=device, dtype=torch.float32).unbind(1)
        return {
            "empm_E_mpa": e, "empm_nu": nu, "empm_density": density,
            "empm_yield_stress_pa": yield_stress, "empm_viscosity_pa_s": viscosity, "empm_table_friction": table_friction,
            "empm_kept_bend": kept_bend,
            "E_base_mpa": e, "nu_base": nu, "E_delta_mpa": torch.zeros_like(e), "nu_delta": torch.zeros_like(nu),
        }


class EMPMDifferentiableSimulator(nn.Module):
    """Batched EMPM rollouts with gradients to E, nu and the initial particles.

    ``particle_source='rollout'`` starts from tracked points, which keep their
    correspondence for trajectory loss. ``'gaussians'`` moves predicted Gaussians
    for Chamfer and dynamic-rendering supervision.
    """

    def __init__(self, config: EMPMSimulatorConfig | None = None):
        super().__init__()
        self.config = config or EMPMSimulatorConfig()
        self.config.validate()
        self._batch_selection_cache: dict[tuple[str, ...], torch.Tensor] = {}
        self._observed_seed_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(self, backend_output: Mapping[str, Any], batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        rollout = batch["rollout"]
        object_values = rollout["object_points_m"]
        recorded = object_values is not None  # some datasets have a scene but no recorded motion
        if not recorded and (
            self.config.particle_source == "rollout" or self.config.gaussian_initialization != "physgm"
        ):
            raise ValueError("Starting from observed points needs a dataset with recorded motion")
        xyz = object_values if self.config.particle_source == "rollout" else backend_output["gaussians"]["xyz"]
        batch_size = xyz.shape[0]
        device = xyz.device
        if recorded and not all(
            isinstance(rollout[key], torch.Tensor) and rollout[key].shape[0] == batch_size
            for key in ("object_points_m", "controller_points_m", "point_visibility", "motion_valid")
        ):
            raise TypeError("Batched EMPM requires fixed-shape rollout tensors")
        available = object_values.shape[1] if recorded else batch["scene"]["intervals_s"].shape[1] + 1
        frames = min(self.config.max_frames, available)
        sample_ids = batch.get(
            "sample_id", list(map(str, range(batch_size)))
        )
        target_tensor = object_values[:, :frames] if recorded else None
        gaussian_indices = None
        point_mask = None
        particle_count = self.config.max_particles

        if self.config.particle_source == "rollout":
            particle_count = target_tensor.shape[2]
            initial_metric = target_tensor[:, 0]
            point_mask = batch["rollout"].get("initial_surface_mask")
        elif self.config.gaussian_initialization in {"observed_depth", "observed_surface"}:
            measured_surface = self.config.gaussian_initialization == "observed_surface"
            if measured_surface:
                point_mask = batch["rollout"]["initial_surface_mask"].bool()
                if point_mask.shape[1] > self.config.max_particles:
                    raise ValueError("Initial surface capacity exceeds the configured MPM particle capacity")
            cache_key = tuple(str(value) for value in sample_ids)
            if self.config.cache_particle_selection:
                cache_key = (
                    cache_key,
                    tuple(batch["input_camera_idx"].flatten().tolist()),
                    tuple(batch["input_frame_idx"].flatten().tolist()),
                )
            cached = self._observed_seed_cache.get(cache_key)
            if self.config.cache_particle_selection and cached is not None:
                gaussian_indices, initial_metric = (value.to(device) for value in cached)
            else:
                with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                    opacity = backend_output["gaussians"]["opacity"].reshape(batch_size, -1)
                    if measured_surface:
                        initial_metric = batch["rollout"]["initial_surface_m"].float()
                        gaussian_indices = observed_surface_gaussian_indices(batch, initial_metric, point_mask, opacity)
                    else:
                        gaussian_indices, initial_metric = observed_gaussian_seeds(
                            batch, target_tensor[:, 0], opacity, particle_count,
                            self.config.observed_depth_match_radius_px,
                        )
                if self.config.cache_particle_selection:
                    self._observed_seed_cache[cache_key] = (
                        gaussian_indices.cpu(), initial_metric.cpu()
                    )
            particle_count = gaussian_indices.shape[1]
        else:
            cache_key = tuple(str(value) for value in sample_ids)
            cached = self._batch_selection_cache.get(cache_key)
            if self.config.cache_particle_selection and cached is not None:
                gaussian_indices = cached.to(device)
            else:
                opacity = backend_output["gaussians"]["opacity"].reshape(
                    batch_size, -1
                )
                if self.config.opacity_selection == "topk":
                    gaussian_indices = opacity.topk(particle_count, dim=1).indices
                else:
                    gaussian_indices = torch.arange(
                        particle_count, device=device
                    ).expand(batch_size, -1)
                if self.config.cache_particle_selection:
                    self._batch_selection_cache[cache_key] = (
                        gaussian_indices.detach().cpu()
                    )
            batch_index = torch.arange(batch_size, device=device)[:, None]
            initial_model = backend_output["gaussians"]["xyz"][
                batch_index, gaussian_indices
            ]
            initial_metric = transform_points(
                initial_model, batch["metric"]["model_to_world"]
            )
            if self.config.align_gaussians_to_observation and recorded:
                predicted_center = initial_metric.detach().mean(dim=1, keepdim=True)
                observed_center = target_tensor[:, 0].detach().mean(
                    dim=1, keepdim=True
                )
                predicted_radius = torch.linalg.vector_norm(
                    initial_metric.detach() - predicted_center, dim=-1
                ).quantile(self.config.alignment_quantile, dim=1)
                observed_radius = torch.linalg.vector_norm(
                    target_tensor[:, 0].detach() - observed_center, dim=-1
                ).quantile(self.config.alignment_quantile, dim=1)
                scale = (
                    observed_radius.clamp_min(self.config.alignment_min_radius_m)
                    / predicted_radius.clamp_min(
                        self.config.alignment_min_radius_m
                    )
                ).clamp(
                    self.config.alignment_scale_min,
                    self.config.alignment_scale_max,
                )
                initial_metric = (
                    initial_metric - predicted_center
                ) * scale[:, None, None] + observed_center

        e_pa, nu, bulk_pa, shear_pa = self._decode_material(backend_output, device)
        spreads, e_points, nu_points = {}, e_pa, nu
        chosen = {name: backend_output.get(key) for name, key in (("E", "empm_E_mpa_per_gaussian"), ("nu", "empm_nu_per_gaussian"))}
        if gaussian_indices is not None and any(value is not None for value in chosen.values()):
            rows = torch.arange(batch_size, device=device)[:, None]
            used = torch.ones_like(gaussian_indices, dtype=torch.bool) if point_mask is None else point_mask.bool()
            for name, every in chosen.items():
                if every is None:
                    continue
                if every.shape != backend_output["gaussians"]["opacity"].shape[:2]:
                    raise ValueError(f"Per-point {name} needs one value for every Gaussian")
                each = every[rows, gaussian_indices].float()
                with torch.autocast(device_type=device.type, enabled=False):
                    # Neighbours share it. Stiffness spans decades, so its mean is taken in logarithms.
                    each = each.log() if name == "E" else each
                    each = shared(each[..., None], used, initial_metric.float(), self.config.material_share_m)[..., 0]
                    spreads["material_log_E" if name == "E" else "material_nu"] = each + math.log(1e6) if name == "E" else each
                    each = each.exp() if name == "E" else each
                with torch.no_grad():
                    if name == "E":
                        reported = torch.stack([value[mask].log().mean().exp() for value, mask in zip(each, used)]) * 1e6  # geometric mean
                    else:
                        reported = torch.stack([value[mask].mean() for value, mask in zip(each, used)])
                    unit, scale = ("_pa", 1e6) if name == "E" else ("", 1.0)
                    ends = torch.stack([value[mask].quantile(value.new_tensor([0.05, 0.95])) for value, mask in zip(each, used)]) * scale
                    spreads |= {f"{name}_low{unit}": ends[:, 0], f"{name}_high{unit}": ends[:, 1], f"{name}_points{unit}": each.detach() * scale}
                if name == "E":
                    e_points, e_pa = each * 1e6, reported
                else:
                    nu_points, nu = each, reported
            shear_pa, bulk_pa = e_pa / (2.0 * (1.0 + nu)), e_pa / (3.0 * (1.0 - 2.0 * nu))
            spreads |= {"material_points_m": initial_metric.detach().float(), "material_point_mask": used}
        simulated_metric, deformation, diagnostics = self._rollout(
            initial_metric, point_mask, e_points, nu_points, frames, batch, needs_deformation=gaussian_indices is not None,
            yield_stress=backend_output.get("empm_yield_stress_pa"), viscosity=backend_output.get("empm_viscosity_pa_s"),
            density=backend_output.get("empm_density"), table_friction=backend_output.get("empm_table_friction"),
            kept_bend=backend_output.get("empm_kept_bend"),
        )
        output = {
            "object_points_m": simulated_metric,
            "E_pa": e_pa,
            "nu": nu,
            "bulk_modulus_pa": bulk_pa,
            "shear_modulus_pa": shear_pa,
            **diagnostics,
            **spreads,
        }
        if recorded:
            output["target_object_points_m"] = target_tensor
            output["target_visibility"] = rollout["point_visibility"][:, :frames].bool()
            output["target_motion_valid"] = rollout["motion_valid"][:, :frames].bool()
        if point_mask is not None:
            output["object_point_mask"] = point_mask
        if gaussian_indices is not None:
            precision = torch.autocast(device_type=device.type, enabled=False) if point_mask is not None else nullcontext()
            with precision:
                simulated_model = transform_points(
                    simulated_metric, batch["metric"]["world_to_model"]
                )
                output["gaussian_xyz_model"] = simulated_model
                output["gaussian_indices"] = gaussian_indices
                world_to_model = batch["metric"]["world_to_model"][:, :3, :3]
                model_to_world = batch["metric"]["model_to_world"][:, :3, :3]
                deformation_model = (
                    world_to_model[:, None, None]
                    @ deformation
                    @ model_to_world[:, None, None]
                )
                output["deformation_gradients_model"] = deformation_model
                output["deformed_gaussians"] = self._deform_gaussians_batched(
                    backend_output,
                    gaussian_indices,
                    simulated_model,
                    deformation_model,
                )
            if point_mask is not None:
                output["deformed_gaussians"]["valid_mask"] = point_mask
        return output

    def _rollout(self, initial, point_mask, e_pa, nu, frames, batch, *, needs_deformation, yield_stress=None, viscosity=None, density=None, table_friction=None, kept_bend=None):
        """Return positions (B, T, N, 3), deformation (B, T, N, 3, 3) and diagnostics.

        Friction belongs to the object as much as to the table: ``table_friction`` (B,) of a known object
        replaces the scene's common value. ``kept_bend`` (B,) is how much of the bend of the first frame has
        become its natural shape, 0 by default: a new rope is straight, a cable stored in a coil is not.
        ``e_pa`` and ``nu`` are (B,), or (B, N) for the particles of ``initial``. Where the recording starts in the middle of a
        motion, the object starts with the velocity it has there, ``batch["rollout"]["initial_velocity_m_s"]``.
        """
        if batch.get("scene") is None:
            raise KeyError("The simulator needs batch['scene']. Enable include_scene on the dataset.")
        values = {key: value[:, :frames] if key in {"body_rotation", "body_position"}
                  else value[:, :frames - 1] if key == "intervals_s" else value
                  for key, value in batch["scene"].items()}
        if table_friction is not None:
            values["plane_friction"] = table_friction
        scene = Scene(**{key: values[key] for key in Scene.KEYS})
        count = initial.shape[1]
        active = torch.ones(initial.shape[:2], dtype=torch.bool, device=initial.device) if point_mask is None else point_mask.bool()
        postprocess = Postprocess(self.config.fill_spacing_m, self.config.thin_fill_spacing_m, self.config.thin_below_m, self.config.dx_m)
        with torch.autocast(device_type=initial.device.type, enabled=False):
            # The object is completed from the whole recording: the hand may first touch it after the simulated frames.
            whole = postprocess(initial.float(), active, batch["scene"], kept_bend)
            if e_pa.ndim == 2:
                e_pa = spread(e_pa.log()[..., None], active, whole.position, whole.active)[..., 0].exp()
            if nu.ndim == 2:
                nu = spread(nu[..., None], active, whole.position, whole.active)[..., 0]
            velocity = self._initial_velocity(batch, initial, active, whole)
            result = simulate(whole.position, e_pa, nu, scene, self.config.scene_mpm(), whole.active, whole.volume, yield_stress, viscosity, density, whole.bend, needs_deformation, velocity)
        deformation = result["deformation"][:, :, :count] if needs_deformation else None
        return result["positions"][:, :, :count], deformation, {
            "substeps_per_frame": result["substeps"].float().mean().to(initial.device),
            "simulated_particles": whole.active.sum(1).float().mean(),
        }

    def _initial_velocity(self, batch, initial, active, whole):
        """Velocity of all particles (B, N, 3) in the first frame, or None when it is not recorded or zero."""
        rollout = batch.get("rollout") or {}
        recorded = rollout.get("initial_velocity_m_s")
        if recorded is None or not recorded.any():
            return None
        source, mask = rollout["object_points_m"][:, 0].float(), rollout["point_visibility"][:, 0].bool()
        same = source.shape == initial.shape and torch.equal(source, initial.float())
        recorded = shared(recorded.float(), mask, source, self.config.dx_m)  # single points carry the noise of their depth
        if same:
            return spread(recorded, active & mask, whole.position, whole.active)
        joined = torch.cat((source, whole.position), 1)
        present = torch.cat((mask, whole.active), 1)
        return spread(recorded, mask, joined, present)[:, source.shape[1]:]

    def _decode_material(
        self, backend_output: Mapping[str, Any], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode dimensionless PhysGM latents into bounded physical values."""

        del device
        e_mpa = backend_output.get("empm_E_mpa")
        nu = backend_output.get("empm_nu")
        if not isinstance(e_mpa, torch.Tensor):
            e_mpa = torch.full_like(
                backend_output["E_mu"].float(), self.config.E_mpa_bias
            )
        if not isinstance(nu, torch.Tensor):
            nu = torch.full_like(
                backend_output["nu_mu"].float(), self.config.nu_bias
            )
        e_mpa = e_mpa.float().clamp(
            self.config.E_mpa_min, self.config.E_mpa_max
        )
        e_pa = e_mpa * 1e6
        nu = nu.float().clamp(self.config.nu_min, self.config.nu_max)
        shear_pa = e_pa / (2.0 * (1.0 + nu))
        bulk_pa = e_pa / (3.0 * (1.0 - 2.0 * nu))
        return e_pa, nu, bulk_pa, shear_pa

    def _deform_gaussians_batched(
        self,
        backend_output: Mapping[str, Any],
        indices: torch.Tensor,
        xyz_model: torch.Tensor,
        deformation_model: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        gaussians = backend_output["gaussians"]
        batch_index = torch.arange(indices.shape[0], device=indices.device)[:, None]
        scale = gaussians["scale"][batch_index, indices].float().exp()
        rotation = gaussians["rotation"][batch_index, indices].float()
        rotation_matrix = _quaternion_to_matrix(rotation)
        covariance_factor = (
            deformation_model
            @ rotation_matrix[:, None]
            @ torch.diag_embed(scale)[:, None]
        )
        covariance = covariance_factor @ covariance_factor.transpose(-1, -2)
        covariance = covariance + self.config.covariance_epsilon * torch.eye(
            3, device=covariance.device
        )
        return {
            "xyz": xyz_model,
            "covariance": covariance,
            "feature": gaussians["feature"][batch_index, indices],
            "opacity": gaussians["opacity"][batch_index, indices],
            "indices": indices,
        }


class DifferentiableMPM(nn.Module):
    """Run tracked-point and predicted-Gaussian MPM paths together.

    The tracked path provides correspondence-aware trajectory loss to E/nu.
    The Gaussian path adds Chamfer and dynamic rendering. The batched solver
    also propagates gradients through simulation to the initial geometry.
    """

    def __init__(
        self,
        config: EMPMSimulatorConfig | None = None,
        *,
        fixed_nu: float | None = None,
        material_sequences: Sequence[Sequence[str]] | None = None,
        known_materials: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
        known_density: Mapping[str, Mapping[str, float]] | None = None,
        gaussian_rollout: bool = True,
    ):
        """``known_density[dataset][sequence]`` in kg/m3 goes with a predicted material, as motion only tells E over density."""
        super().__init__()
        if known_density is not None and known_materials is not None:
            raise ValueError("known_materials already name the density")
        self.known_density = None if known_density is None else {
            (source, name): float(value) for source, entries in known_density.items() for name, value in entries.items()}
        if self.known_density is not None and not all(0 < value < math.inf for value in self.known_density.values()):
            raise ValueError("Every known density must be positive")
        base = config or EMPMSimulatorConfig()
        if (base.E_per_point or base.nu_per_point) and (base.gaussian_initialization != "observed_surface" or not gaussian_rollout):
            raise ValueError("A material for every point needs gaussian_initialization 'observed_surface', where recorded points have pixels")
        self.fit_material_directly = material_sequences is not None
        self.material_from_batch = self.fit_material_directly or known_materials is not None
        self.material_head = KnownEMPMMaterial(base, known_materials) if known_materials is not None else (
            SequenceEMPMMaterial(base, material_sequences, fixed_nu)
            if material_sequences is not None else EMPMMaterialHead(base, fixed_nu=fixed_nu)
        )
        self.tracked = replace(base, particle_source="rollout").build()
        self.gaussian = (
            replace(base, particle_source="gaussians").build()
            if gaussian_rollout and not self.fit_material_directly else None
        )

    def material(self, backend_output: Mapping[str, Any], batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """What the simulator has to know about the material of each object."""
        material = self.material_head(batch if self.material_from_batch else backend_output)
        if self.known_density is not None:
            keys = list(zip(batch["dataset_name"], batch["sequence_id"], strict=True))
            if missing := [key for key in keys if key not in self.known_density]:
                raise KeyError(f"No known density for {missing}")
            material["empm_density"] = material["empm_E_mpa"].new_tensor([self.known_density[key] for key in keys], dtype=torch.float32)
        return material

    def forward(
        self, backend_output: Mapping[str, Any], batch: Mapping[str, Any]
    ) -> dict[str, torch.Tensor]:
        material = self.material(backend_output, batch)
        material_backend = dict(backend_output)
        material_backend.update(material)
        recorded = batch["rollout"]["object_points_m"] is not None
        if not recorded and self.gaussian is None:
            raise ValueError("Without recorded motion only the predicted Gaussians can be simulated")
        if not recorded:
            tracked = output = dict(self.gaussian(material_backend, batch))
        elif self.gaussian is not None and self.gaussian.config.gaussian_initialization == "observed_surface":
            tracked = self.gaussian(material_backend, batch)
            output = dict(tracked)
        else:
            tracked = self.tracked(material_backend, batch)
            output = dict(tracked if self.gaussian is None else self.gaussian(material_backend, batch))
        if recorded:
            output["tracked_object_points_m"] = tracked["object_points_m"]
            for key in ("target_object_points_m", "target_visibility", "target_motion_valid"):
                output[f"tracked_{key}"] = tracked[key]
        output["tracked_E_pa"] = tracked["E_pa"]
        output["tracked_nu"] = tracked["nu"]
        output["E_delta_mpa"] = material["E_delta_mpa"]
        output["nu_delta"] = material["nu_delta"]
        output["E_base_mpa"] = material["E_base_mpa"]
        output["nu_base"] = material["nu_base"]
        return output


# Compatibility name used by the first integration scripts.
DualPathEMPMSimulator = DifferentiableMPM
