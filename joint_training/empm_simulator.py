"""Differentiable adapter from unified PhysGM output to EMPM MPM."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .data.common import transform_points
from .empm_contacts import (
    DEFORM360_PADDED_POINT_M,
    EMPM_CONTACT_HALF_WIDTH,
    deform360_jaw_taxels,
    deform360_jaw_tracks,
    deform360_table_point,
    jaw_contact_mask,
)
from .observed_geometry import observed_gaussian_seeds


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
    particle_source: str = "rollout"
    max_frames: int = 5
    max_particles: int = 4096
    grid_size: int = 32
    grid_lim: float = 1.0
    frame_dt: float = 1.0 / 30.0
    sim_dt: float = 1e-3
    density: float = 2000.0
    particle_volume_scale: float = 1.0
    coordinate_mode: str = "metric"
    empm_coordinate_scale_m: float = 5.0
    particle_volume_mode: str = "occupied_cells"
    fixed_particle_volume: float = 1e-5
    controller_velocity_mode: str = "metric_per_second"
    empm_controller_velocity_scale: float = 100.0
    add_empm_ground: bool = False
    material_parameterization: str = "empm_E_nu"
    E_mpa_bias: float = 0.008
    E_mpa_min: float = 1e-6
    E_mpa_max: float = 1.0
    nu_bias: float = 0.3
    material_hidden_dim: int = 32
    material: str = "jelly"
    gravity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpic_damping: float = 0.0
    grid_v_damping_scale: float = 1.1
    plastic_viscosity: float = 0.0
    softening: float = 0.1
    friction_angle: float = 25.0
    yield_stress: float | None = None
    hardening: float | None = None
    xi: float | None = None
    add_bounding_box: bool = True
    controller_points_per_gripper: int = 768
    controller_padding_cells: float = 1.5
    deform360_contact_distance_m: float = 0.003
    deform360_support_y_m: float = -0.01
    align_gaussians_to_observation: bool = True
    gaussian_initialization: str = "physgm"
    observed_depth_match_radius_px: float = 3.0
    covariance_epsilon: float = 1e-6
    grid_usable_fraction: float = 0.6
    min_domain_size_m: float = 0.02
    alignment_quantile: float = 0.95
    alignment_min_radius_m: float = 1e-4
    alignment_scale_min: float = 0.01
    alignment_scale_max: float = 100.0
    nu_min: float = 0.01
    nu_max: float = 0.45
    opacity_selection: str = "topk"
    cache_particle_selection: bool = False
    adjoint_max_abs: float = 1e4
    initial_position_grad_scale: float = 1.0
    implementation: str = "batched"
    native_source_root: str = str(Path(__file__).resolve().parents[1] / "empm")

    def validate(self) -> None:
        if self.implementation not in {"batched", "native"}:
            raise ValueError("EMPM implementation must be 'batched' or 'native'")
        if self.particle_source not in {"rollout", "gaussians"}:
            raise ValueError("particle_source must be 'rollout' or 'gaussians'")
        if self.material_parameterization != "empm_E_nu":
            raise ValueError("material_parameterization must be 'empm_E_nu'")
        if self.coordinate_mode not in {"metric", "empm"}:
            raise ValueError("coordinate_mode must be 'metric' or 'empm'")
        if self.particle_volume_mode not in {"occupied_cells", "fixed"}:
            raise ValueError(
                "particle_volume_mode must be 'occupied_cells' or 'fixed'"
            )
        if self.controller_velocity_mode not in {
            "metric_per_second",
            "empm_displacement",
        }:
            raise ValueError("Unknown controller_velocity_mode")
        if self.deform360_contact_distance_m <= 0:
            raise ValueError("Deform360 contact distance must be positive")
        if self.max_frames < 2 or self.max_particles <= 0 or self.grid_size <= 0:
            raise ValueError("MPM frame, particle, and grid counts must be positive")
        if self.grid_lim <= 0 or self.frame_dt <= 0 or self.sim_dt <= 0:
            raise ValueError("MPM spatial and time scales must be positive")
        if not 0 < self.grid_usable_fraction <= 1:
            raise ValueError("grid_usable_fraction must be in (0,1]")
        if self.min_domain_size_m <= 0:
            raise ValueError("min_domain_size_m must be positive")
        if not 0 < self.alignment_quantile <= 1:
            raise ValueError("alignment_quantile must be in (0,1]")
        if self.opacity_selection not in {"topk", "first"}:
            raise ValueError("opacity_selection must be 'topk' or 'first'")
        if self.gaussian_initialization not in {"physgm", "observed_depth"}:
            raise ValueError("Unknown Gaussian initialization")
        if self.observed_depth_match_radius_px <= 0:
            raise ValueError("Observed-depth match radius must be positive")
        if self.particle_volume_scale <= 0 or self.covariance_epsilon <= 0:
            raise ValueError("Particle volume and covariance epsilon must be positive")
        if (
            self.empm_coordinate_scale_m <= 0
            or self.fixed_particle_volume <= 0
            or self.empm_controller_velocity_scale <= 0
        ):
            raise ValueError("EMPM coordinate scale and fixed volume must be positive")
        if not self.nu_min < self.nu_max < 0.5:
            raise ValueError("Poisson-ratio bounds must be ordered below 0.5")
        if not 0 < self.E_mpa_min < self.E_mpa_max:
            raise ValueError("EMPM E bounds must be positive and ordered")
        if self.material_hidden_dim <= 0:
            raise ValueError("material_hidden_dim must be positive")
        if not self.alignment_scale_min <= self.alignment_scale_max:
            raise ValueError("Alignment scale bounds are inverted")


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
        if fixed_nu is not None:
            self.nu_head.requires_grad_(False)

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
        e_delta = self.E_head(hidden).squeeze(-1)
        e_base_mpa = torch.full_like(e_delta, self.config.E_mpa_bias)
        e_mpa = (e_base_mpa + e_delta).clamp(
            self.config.E_mpa_min, self.config.E_mpa_max
        )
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
            name: nn.Parameter(torch.tensor(config.E_mpa_bias)) for name in names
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
        e = torch.stack([self.E_head[name] for name in names]).clamp(
            self.config.E_mpa_min, self.config.E_mpa_max
        )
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


class EMPMDifferentiableSimulator(nn.Module):
    """Run short, batch-size-one EMPM rollouts with gradients to E and nu.

    ``particle_source='rollout'`` is the first integration gate: ground-truth
    initial tracked points isolate physics-head learning. ``'gaussians'`` uses
    opacity-selected predicted Gaussian means and is intended for Chamfer and
    dynamic-rendering supervision because point correspondence is unavailable.
    """

    def __init__(self, config: EMPMSimulatorConfig | None = None):
        super().__init__()
        self.config = config or EMPMSimulatorConfig()
        self.config.validate()
        self._particle_selection_cache: dict[str, torch.Tensor] = {}
        self._batch_selection_cache: dict[tuple[str, ...], torch.Tensor] = {}
        self._observed_seed_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._runtime = None

    def forward(
        self, backend_output: Mapping[str, Any], batch: Mapping[str, Any]
    ) -> dict[str, torch.Tensor]:
        xyz = (
            batch["rollout"]["object_points_m"]
            if self.config.particle_source == "rollout" else backend_output["gaussians"]["xyz"]
        )
        if xyz.shape[0] < 1:
            raise ValueError("EMPM batch cannot be empty")
        if self.config.implementation == "native":
            if xyz.shape[0] != 1:
                raise ValueError("Original EMPM requires dataloader.batch_sizes.<dataset>=1. Use mpm=empm for larger batches.")
            if xyz.device != torch.device("cuda:0"):
                raise ValueError("Original EMPM requires cuda:0. Select the physical GPU with CUDA_VISIBLE_DEVICES.")
        try:
            import warp as wp
        except ImportError as exc:
            raise ImportError(
                "EMPMDifferentiableSimulator requires warp-lang==1.8.1 and "
                "jaxtyping. Install scripts/requirements-empm-mpm.txt."
            ) from exc

        if xyz.is_cuda:
            wp.set_mempool_enabled(str(xyz.device), True)
            wp.set_mempool_release_threshold(str(xyz.device), 0)
        return self._forward_batch(backend_output, batch, wp)

    def _forward_batch(self, backend_output, batch, wp) -> dict[str, torch.Tensor]:
        """Prepare the same scene inputs for either EMPM solver."""

        native = self.config.implementation == "native"
        native_inference = native and not torch.is_grad_enabled()
        if native:
            from .empm_upstream import load_upstream_mpm

            trail, model_type, state_type, solver_type = load_upstream_mpm(
                Path(self.config.native_source_root).resolve()
            )
        else:
            from .empm_mpm.interface import MPMDifferentiableSimulationTrail as trail
            from .empm_mpm.mpm_data_structure import MPMModelStruct as model_type
            from .empm_mpm.mpm_data_structure import MPMStateStruct as state_type
            from .empm_mpm.mpm_solver_diff import MPMWARPDiff as solver_type

        object_values = batch["rollout"]["object_points_m"]
        xyz = object_values if self.config.particle_source == "rollout" else backend_output["gaussians"]["xyz"]
        batch_size = xyz.shape[0]
        device = xyz.device
        controller_values = batch["rollout"]["controller_points_m"]
        visibility_values = batch["rollout"]["point_visibility"]
        motion_values = batch["rollout"]["motion_valid"]
        if not all(
            isinstance(value, torch.Tensor) and value.shape[0] == batch_size
            for value in (
                object_values,
                controller_values,
                visibility_values,
                motion_values,
            )
        ):
            raise TypeError("Batched EMPM requires fixed-shape rollout tensors")
        frames = min(self.config.max_frames, object_values.shape[1])
        sample_ids = batch.get(
            "sample_id", list(map(str, range(batch_size)))
        )
        target_tensor = object_values[:, :frames]
        visibility_tensor = visibility_values[:, :frames].bool()
        motion_tensor = motion_values[:, :frames].bool()
        gaussian_indices = None
        particle_count = self.config.max_particles

        if self.config.particle_source == "rollout":
            particle_count = target_tensor.shape[2]
            initial_metric = target_tensor[:, 0]
        elif self.config.gaussian_initialization == "observed_depth":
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
                    gaussian_indices, initial_metric = observed_gaussian_seeds(
                        batch,
                        target_tensor[:, 0],
                        backend_output["gaussians"]["opacity"].reshape(batch_size, -1),
                        particle_count,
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
            if self.config.align_gaussians_to_observation:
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

        scene_offsets = torch.arange(
            batch_size, device=device, dtype=torch.float32
        ).view(batch_size, 1, 1)
        initial_sim = 0.5 + initial_metric / self.config.empm_coordinate_scale_m
        initial_sim[..., :1] = initial_sim[..., :1] + scene_offsets
        initial_packed = initial_sim.reshape(-1, 3).contiguous().float()

        controller_tracks = controller_values[:, :frames]
        native_half_sizes = None
        native_initial_centers = None
        initial_jaw_gap = None
        jaw_taxels_sim = None
        dataset_names = batch.get("dataset_name")
        sources = {dataset_names} if isinstance(dataset_names, str) else set(dataset_names or ())
        is_deform360 = sources == {"deform360"}
        if is_deform360:
            if native:
                # The upstream Deform360 input adapter chooses a measured taxel
                # in metric coordinates on CPU, then anchors it in the native grid.
                controller_tracks, _, initial_jaw_gap = deform360_jaw_tracks(
                    controller_tracks.detach().cpu(), target_tensor[:, 0].detach().cpu(),
                    self.config.controller_points_per_gripper,
                )
                controller_tracks = controller_tracks.to(device)
                recorded_jaws = (controller_tracks[0, 0] != DEFORM360_PADDED_POINT_M).any(dim=-1)
                native_half_sizes = recorded_jaws[:, None].expand(-1, 3).to(initial_packed.dtype) * EMPM_CONTACT_HALF_WIDTH
            else:
                controller_tracks, native_half_sizes = self._deform360_controller_boundaries(
                    controller_tracks, target_tensor[:, 0]
                )
            jaw_taxels_sim = 0.5 + deform360_jaw_taxels(
                controller_values[:, :frames], self.config.controller_points_per_gripper
            ) / self.config.empm_coordinate_scale_m
            jaw_taxels_sim[..., 0] += scene_offsets.view(batch_size, 1, 1, 1)
        elif sources == {"empm"}:
            controller_tracks, native_half_sizes = self._empm_controller_boundaries(
                controller_tracks, target_tensor[:, 0], batch["sequence_id"]
            )
        controller_sim = 0.5 + controller_tracks / self.config.empm_coordinate_scale_m
        controller_sim[..., 0] += torch.arange(
            batch_size, device=device, dtype=controller_sim.dtype
        ).view(batch_size, 1, 1)
        if initial_jaw_gap is not None:
            observed_sim = 0.5 + target_tensor[0, 0] / self.config.empm_coordinate_scale_m
            measured_centers = controller_sim[0, 0]
            nearest = torch.cdist(measured_centers, observed_sim).argmin(dim=-1)
            close = initial_jaw_gap[0].to(device) <= self.config.deform360_contact_distance_m
            native_initial_centers = torch.where(close[:, None], observed_sim[nearest], measured_centers)
        controller_packed = controller_sim.permute(1, 0, 2, 3).reshape(
            frames, -1, 3
        ).contiguous().float()

        e_pa, nu, bulk_pa, shear_pa = self._decode_material(backend_output, device)
        substeps = max(1, int(self.config.frame_dt / self.config.sim_dt))
        total_substeps = (frames - 1) * substeps
        total_particles = initial_packed.shape[0]
        zero_velocity = torch.zeros_like(initial_packed)
        volume = torch.full(
            (total_particles,),
            self.config.fixed_particle_volume,
            device=device,
            dtype=torch.float32,
        )
        density = torch.full(
            (total_particles,), self.config.density, device=device, dtype=torch.float32
        )
        selection = torch.ones(total_particles, device=device, dtype=torch.bool)
        grid_shape = self.config.grid_size if native else (
            batch_size * self.config.grid_size,
            self.config.grid_size,
            self.config.grid_size,
        )
        grid_lim = float(batch_size) * self.config.grid_lim

        runtime_key = (str(device), total_particles, grid_shape, is_deform360,
                       controller_packed.shape[1], native_inference)
        requires_grad = not native_inference
        if self._runtime is None or self._runtime[0] != runtime_key:
            state = state_type()
            state.init(total_particles, device=str(device), requires_grad=requires_grad)
            state.from_torch(
                initial_packed,
                volume,
                None,
                zero_velocity,
                n_grid=grid_shape,
                grid_lim=grid_lim,
                device=str(device),
                requires_grad=requires_grad,
            )
            state.reset_density(
                tensor_density=density,
                selection_mask=None,
                device=str(device),
                update_mass=True,
            )
            model = model_type()
            model.init(total_particles, device=str(device), requires_grad=requires_grad)
            model.init_other_params(
                n_grid=grid_shape, grid_lim=grid_lim, device=str(device)
            )
            gravity = self.config.gravity
            if is_deform360:
                gravity = (0.0, -(sum(value**2 for value in gravity) ** 0.5), 0.0)
            model.gravitational_accelaration = wp.vec3(*gravity)
            solver = solver_type(substeps, gaussian_indices is not None) if native else solver_type()
            solver.initialize(
                total_particles,
                n_grid=grid_shape,
                grid_lim=grid_lim,
                device=str(device),
            )
            solver.set_parameters_dict(
                model,
                state,
                {
                    "material": self.config.material,
                    "rpic_damping": self.config.rpic_damping,
                    "grid_v_damping_scale": self.config.grid_v_damping_scale,
                    "plastic_viscosity": self.config.plastic_viscosity,
                    "softening": self.config.softening,
                    "friction_angle": self.config.friction_angle,
                },
                device=str(device),
            )
            if is_deform360:
                table = deform360_table_point(
                    self.config.deform360_support_y_m,
                    self.config.empm_coordinate_scale_m,
                    self.config.grid_lim / self.config.grid_size,
                )
                solver.add_surface_collider(table, (0.0, 1.0, 0.0), "sticky", 0.0)
            else:
                solver.add_surface_collider((0.0, 0.0, 0.5), (0.0, 0.0, 1.0), "sticky", 0.0)
            register_boundaries = True
            self._runtime = (runtime_key, state, model, solver)
        else:
            _, state, model, solver = self._runtime
            register_boundaries = False
        solver.time = 0.0
        original_step = solver.p2g2p_differentiable
        controller_step = original_step
        contact_half_sizes = native_half_sizes
        if jaw_taxels_sim is not None:
            contact_half_sizes, controller_step = self._schedule_deform360_contacts(
                solver, jaw_taxels_sim, initial_sim, native_half_sizes, substeps
            )
        boundary_diagnostics = self._add_controller_boundaries(
            solver,
            controller_packed,
            initial_packed,
            substeps,
            self.config.grid_lim,
            register=register_boundaries,
            native_half_sizes=contact_half_sizes,
            native_initial_centers=native_initial_centers,
        )
        solver.p2g2p_differentiable = controller_step
        try:
            trail_inputs = (
                solver,
                state,
                model,
                substeps,
                self.config.sim_dt,
                total_substeps,
                initial_packed,
                zero_velocity,
            )
            if native_inference:
                solver.sample_at_frame_end = True
                state.reset_state(initial_packed, None, zero_velocity, device=str(device), requires_grad=False)
                solver.set_E_nu(model, e_pa[0].item(), nu[0].item(), device=str(device))
                solver.prepare_mu_lam(model, state, device=str(device))
                simulated = solver.advance_frames(state, model, frames - 1, self.config.sim_dt, str(device))
                simulated_F = solver.take_deformation()
            elif native:
                # The upstream scalar E interface expects MPa. The batched
                # implementation below takes per-particle values in Pa.
                solver.sample_at_frame_end = False
                simulated = trail.apply(
                    *trail_inputs, e_pa[0] / 1e6, nu[0], density, selection,
                    None, str(device), torch.is_grad_enabled(), 0,
                )
                simulated_F = solver.take_deformation()
            else:
                simulated, simulated_F = trail.apply(
                    *trail_inputs,
                    e_pa.repeat_interleave(particle_count),
                    nu.repeat_interleave(particle_count),
                    density, selection, None,
                    self.config.adjoint_max_abs,
                    self.config.initial_position_grad_scale,
                    str(device), True, 0,
                )
        finally:
            solver.p2g2p_differentiable = original_step
        simulated = torch.cat([initial_packed.unsqueeze(0), simulated], dim=0)
        simulated = simulated.view(frames, batch_size, particle_count, 3)
        simulated[..., 0] -= torch.arange(
            batch_size, device=device, dtype=simulated.dtype
        ).view(1, batch_size, 1)
        simulated_metric = (
            simulated - 0.5
        ) * self.config.empm_coordinate_scale_m
        simulated_metric = simulated_metric.permute(1, 0, 2, 3).contiguous()
        output = {
            "object_points_m": simulated_metric,
            "target_object_points_m": target_tensor,
            "target_visibility": visibility_tensor,
            "target_motion_valid": motion_tensor,
            "E_pa": e_pa,
            "nu": nu,
            "bulk_modulus_pa": bulk_pa,
            "shear_modulus_pa": shear_pa,
            "substeps_per_frame": torch.tensor(float(substeps), device=device),
            "effective_sim_dt": torch.tensor(self.config.sim_dt, device=device),
            "particle_volume_sim": torch.tensor(
                self.config.fixed_particle_volume, device=device
            ),
            **boundary_diagnostics,
        }
        if gaussian_indices is not None:
            identity = torch.eye(3, device=device).expand(1, total_particles, 3, 3)
            deformation = torch.cat([identity, simulated_F], dim=0).view(
                frames, batch_size, particle_count, 3, 3
            ).permute(1, 0, 2, 3, 4).contiguous()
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
        return output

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

    def _deform360_controller_boundaries(
        self, controllers: torch.Tensor, initial_objects: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tracks, anchors, gaps = deform360_jaw_tracks(
            controllers, initial_objects, self.config.controller_points_per_gripper
        )
        first = tracks[:, 0]
        close = gaps <= self.config.deform360_contact_distance_m
        starts = torch.where(close[..., None], anchors, first)
        recorded = (first != DEFORM360_PADDED_POINT_M).any(dim=-1)
        half_sizes = recorded[..., None].expand(-1, -1, 3).reshape(-1, 3).to(tracks.dtype)
        return tracks - first[:, None] + starts[:, None], half_sizes * EMPM_CONTACT_HALF_WIDTH

    @staticmethod
    def _empm_controller_boundaries(controllers, initial_objects, sequence_ids):
        """Apply the released EMPM two-hand split and nearest-point anchors."""
        first = controllers[:, 0]
        midline = (first[:, :, 1].amin(dim=1) + first[:, :, 1].amax(dim=1)) * 0.5
        left = first[:, :, 1] < midline[:, None]
        hand_mask = torch.stack((~left, left), dim=1)
        distances = torch.cdist(first, initial_objects)
        closest = distances[:, None].masked_fill(~hand_mask[..., None], torch.inf).argmin(dim=2)
        counts = torch.zeros_like(hand_mask, dtype=distances.dtype)
        counts.scatter_add_(2, closest, torch.ones_like(closest, dtype=distances.dtype))
        indices = counts.argmax(dim=2)
        anchor_indices = distances.gather(
            1, indices[..., None].expand(-1, -1, initial_objects.shape[1])
        ).argmin(dim=-1)
        anchors = initial_objects.gather(1, anchor_indices[..., None].expand(-1, -1, 3))
        tracks = controllers.gather(2, indices[:, None, :, None].expand(-1, controllers.shape[1], -1, 3))
        active = hand_mask.any(dim=-1)
        active[:, 1] &= torch.tensor(["double" in name for name in sequence_ids], device=active.device)
        half_sizes = active[..., None].expand(-1, -1, 3).reshape(-1, 3).to(tracks.dtype)
        return tracks - tracks[:, :1] + anchors[:, None], half_sizes * EMPM_CONTACT_HALF_WIDTH

    def _schedule_deform360_contacts(self, solver, taxels, initial_points, native_widths, substeps):
        import warp as wp

        frames = taxels.shape[1] - 1
        step_widths = native_widths.new_zeros((frames * substeps, *native_widths.shape))
        threshold = self.config.deform360_contact_distance_m / self.config.empm_coordinate_scale_m
        step = solver.p2g2p_differentiable
        active_frame = 0

        def register_frame(frame, points):
            active = jaw_contact_mask(taxels[:, frame], points, threshold).reshape(-1, 1)
            start = frame * substeps
            # Preserve each frame's mask for the native Warp adjoint tape.
            step_widths[start:start + substeps].copy_(native_widths * active)

        with torch.no_grad():
            register_frame(0, initial_points)

        def step_with_contact(model, state, next_state, dt, device="cuda:0"):
            nonlocal active_frame
            frame = min(round(solver.time / dt) // substeps, frames - 1)
            if frame != active_frame:
                with torch.no_grad():
                    register_frame(frame, wp.to_torch(state.particle_x).view_as(initial_points))
                active_frame = frame
            return step(model, state, next_state, dt, device=device)

        return step_widths, step_with_contact

    def _add_controller_boundaries(
        self,
        solver,
        controllers,
        particles,
        substeps,
        domain_size_m,
        *,
        register: bool,
        native_half_sizes: torch.Tensor | None = None,
        native_initial_centers: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if native_half_sizes is None:
            per_gripper = self.config.controller_points_per_gripper
            total_points = controllers.shape[1]
            if total_points % per_gripper != 0:
                raise ValueError(
                    f"Controller point count {total_points} is not divisible by {per_gripper}"
                )
            blocks = controllers.reshape(controllers.shape[0], -1, per_gripper, 3)
            centers = blocks.mean(dim=2)
            half_sizes = (blocks[0] - centers[0, :, None]).abs().amax(dim=1)
            half_sizes = half_sizes + (
                self.config.controller_padding_cells * domain_size_m / self.config.grid_size
            )
        else:
            centers = controllers
            half_sizes = native_half_sizes[0] if native_half_sizes.ndim == 3 else native_half_sizes
        displacements = centers[1:] - centers[:-1]
        if self.config.controller_velocity_mode == "empm_displacement":
            frame_velocities = displacements * self.config.empm_controller_velocity_scale
        else:
            frame_velocities = displacements / self.config.frame_dt
        start_centers = centers[0] if native_initial_centers is None else native_initial_centers
        widths = (native_half_sizes if native_half_sizes is not None else half_sizes).detach()
        if self.config.implementation == "native":
            solver.set_jaw_schedule(start_centers.detach(), widths, frame_velocities.detach(), update=not register)
        else:
            step_indices = torch.arange(len(displacements) * substeps, device=controllers.device)
            frame_indices = step_indices // substeps
            local_steps = (step_indices % substeps).to(controllers.dtype)[:, None, None]
            velocities = frame_velocities[frame_indices]
            if self.config.controller_velocity_mode == "empm_displacement":
                offsets = local_steps * self.config.sim_dt * velocities
            else:
                offsets = (local_steps / float(substeps)) * displacements[frame_indices]
            solver.set_velocity_on_batched_cuboids(
                (centers[frame_indices] + offsets).detach(), widths, velocities.detach(),
                device=str(controllers.device), update=not register,
            )
        distances = torch.cdist(particles, start_centers)
        contact = (
            (particles[None] - start_centers[:, None]).abs()
            < half_sizes[:, None]
        ).all(dim=-1)
        return {
            "controller_particle_min_distance_m": distances.min(),
            "controller_initial_contact_count": contact.sum(),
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
        gaussian_rollout: bool = True,
    ):
        super().__init__()
        base = config or EMPMSimulatorConfig()
        self.fit_material_directly = material_sequences is not None
        self.material_head = (
            SequenceEMPMMaterial(base, material_sequences, fixed_nu)
            if material_sequences is not None else EMPMMaterialHead(base, fixed_nu=fixed_nu)
        )
        self.tracked = EMPMDifferentiableSimulator(
            replace(base, particle_source="rollout")
        )
        self.gaussian = (
            EMPMDifferentiableSimulator(replace(base, particle_source="gaussians"))
            if gaussian_rollout and not self.fit_material_directly else None
        )

    def forward(
        self, backend_output: Mapping[str, Any], batch: Mapping[str, Any]
    ) -> dict[str, torch.Tensor]:
        material = self.material_head(batch if self.fit_material_directly else backend_output)
        material_backend = dict(backend_output)
        material_backend.update(material)
        tracked = self.tracked(material_backend, batch)
        output = dict(tracked if self.gaussian is None else self.gaussian(material_backend, batch))
        output["tracked_object_points_m"] = tracked["object_points_m"]
        output["tracked_target_object_points_m"] = tracked[
            "target_object_points_m"
        ]
        output["tracked_target_visibility"] = tracked["target_visibility"]
        output["tracked_target_motion_valid"] = tracked["target_motion_valid"]
        output["tracked_E_pa"] = tracked["E_pa"]
        output["tracked_nu"] = tracked["nu"]
        output["E_delta_mpa"] = material["E_delta_mpa"]
        output["nu_delta"] = material["nu_delta"]
        output["E_base_mpa"] = material["E_base_mpa"]
        output["nu_base"] = material["nu_base"]
        return output


# Compatibility name used by the first integration scripts.
DualPathEMPMSimulator = DifferentiableMPM
