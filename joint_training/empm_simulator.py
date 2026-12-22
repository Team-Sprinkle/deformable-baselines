"""Differentiable adapter from unified PhysGM output to vendored EMPM MPM."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from .data.common import transform_points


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
    sim_dt: float = 1.0 / 300.0
    density: float = 2000.0
    particle_volume_scale: float = 1.0
    E_min_pa: float = 1e3
    E_max_pa: float = 1e9
    E_log10_mean: float = 7.387210
    E_log10_std: float = 2.456477
    nu_mean: float = 0.398
    nu_std: float = 0.111
    smooth_E_bounds: bool = False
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
    align_gaussians_to_observation: bool = True
    covariance_epsilon: float = 1e-6
    grid_usable_fraction: float = 0.6
    alignment_quantile: float = 0.95
    alignment_min_radius_m: float = 1e-4
    alignment_scale_min: float = 0.01
    alignment_scale_max: float = 100.0
    nu_min: float = 0.01
    nu_max: float = 0.49
    opacity_selection: str = "topk"
    adjoint_max_abs: float = 1e4
    initial_position_grad_scale: float = 1.0

    def validate(self) -> None:
        if self.particle_source not in {"rollout", "gaussians"}:
            raise ValueError("particle_source must be 'rollout' or 'gaussians'")
        if self.max_frames < 2 or self.max_particles <= 0 or self.grid_size <= 0:
            raise ValueError("MPM frame, particle, and grid counts must be positive")
        if self.grid_lim <= 0 or self.frame_dt <= 0 or self.sim_dt <= 0:
            raise ValueError("MPM spatial and time scales must be positive")
        if not 0 < self.grid_usable_fraction <= 1:
            raise ValueError("grid_usable_fraction must be in (0,1]")
        if not 0 < self.alignment_quantile <= 1:
            raise ValueError("alignment_quantile must be in (0,1]")
        if self.opacity_selection not in {"topk", "first"}:
            raise ValueError("opacity_selection must be 'topk' or 'first'")
        if self.particle_volume_scale <= 0 or self.covariance_epsilon <= 0:
            raise ValueError("Particle volume and covariance epsilon must be positive")
        if not self.nu_min < self.nu_max < 0.5:
            raise ValueError("Poisson-ratio bounds must be ordered below 0.5")
        if not self.alignment_scale_min <= self.alignment_scale_max:
            raise ValueError("Alignment scale bounds are inverted")
        ratio = self.frame_dt / self.sim_dt
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError("frame_dt must be an integer multiple of sim_dt")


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

    def forward(
        self, backend_output: Mapping[str, Any], batch: Mapping[str, Any]
    ) -> dict[str, torch.Tensor]:
        try:
            import warp as wp
            from .empm_mpm.interface import MPMDifferentiableSimulationTrail
            from .empm_mpm.mpm_data_structure import MPMModelStruct, MPMStateStruct
            from .empm_mpm.mpm_solver_diff import MPMWARPDiff
        except ImportError as exc:
            raise ImportError(
                "EMPMDifferentiableSimulator requires warp-lang==1.8.1 and "
                "jaxtyping. Install scripts/requirements-empm-mpm.txt."
            ) from exc

        xyz = backend_output["gaussians"]["xyz"]
        if xyz.shape[0] != 1:
            raise ValueError("The initial differentiable EMPM adapter requires batch size 1")
        device = xyz.device
        rollout = batch.get("rollout", {})
        target = rollout.get("object_points_m")
        controllers = rollout.get("controller_points_m")
        if not isinstance(target, torch.Tensor) or not isinstance(
            controllers, torch.Tensor
        ):
            raise KeyError("EMPM rollout requires object and controller trajectories")

        frames = min(self.config.max_frames, target.shape[1])
        if frames < 2:
            raise ValueError("EMPM rollout needs at least two target frames")
        gaussian_indices = None
        if self.config.particle_source == "rollout":
            initial_metric = target[0, 0]
        else:
            initial_model, gaussian_indices = self._select_gaussians(backend_output)
            initial_metric = transform_points(
                initial_model.unsqueeze(0), batch["metric"]["model_to_world"]
            )[0]
            if self.config.align_gaussians_to_observation:
                initial_metric = self._align_to_observation(
                    initial_metric, target[0, 0]
                )

        initial_grid, center_m, scale_to_grid = self._metric_to_grid(initial_metric)
        controller_grid = (controllers[0, :frames] - center_m) * scale_to_grid
        controller_grid = controller_grid + self.config.grid_lim * 0.5
        particle_count = initial_grid.shape[0]
        substeps = int(round(self.config.frame_dt / self.config.sim_dt))
        total_substeps = (frames - 1) * substeps

        zero_velocity = torch.zeros_like(initial_grid)
        cell_volume = (
            (self.config.grid_lim / self.config.grid_size) ** 3
            * self.config.particle_volume_scale
        )
        volume = torch.full(
            (particle_count,), cell_volume, device=device, dtype=torch.float32
        )
        density = torch.full(
            (particle_count,), self.config.density, device=device, dtype=torch.float32
        )
        selection = torch.ones(
            particle_count, device=device, dtype=torch.bool
        )
        log_e = (
            backend_output["E_mu"].float() * self.config.E_log10_std
            + self.config.E_log10_mean
        )
        if self.config.smooth_E_bounds:
            log_min = torch.log10(
                torch.tensor(self.config.E_min_pa, device=device)
            )
            log_max = torch.log10(
                torch.tensor(self.config.E_max_pa, device=device)
            )
            midpoint = 0.5 * (log_min + log_max)
            half_range = 0.5 * (log_max - log_min)
            log_e = midpoint + half_range * torch.tanh(
                (log_e - midpoint) / half_range
            )
        else:
            log_e = log_e.clamp(
                math.log10(self.config.E_min_pa),
                math.log10(self.config.E_max_pa),
            )
        e_pa = 10.0**log_e
        nu = (
            backend_output["nu_mu"].float() * self.config.nu_std
            + self.config.nu_mean
        ).clamp(
            self.config.nu_min, self.config.nu_max
        )
        # EMPM's scalar path broadcasts global material values and averages
        # their particle gradients in backward. E is expressed in MPa at this
        # interface boundary and converted to Pa inside the Warp function.
        e_input = e_pa[0] / 1e6
        nu_input = nu[0]

        state = MPMStateStruct()
        state.init(particle_count, device=str(device), requires_grad=True)
        state.from_torch(
            initial_grid,
            volume,
            None,
            zero_velocity,
            n_grid=self.config.grid_size,
            grid_lim=self.config.grid_lim,
            device=str(device),
            requires_grad=True,
        )
        state.reset_density(
            tensor_density=density,
            selection_mask=None,
            device=str(device),
            update_mass=True,
        )
        model = MPMModelStruct()
        model.init(particle_count, device=str(device), requires_grad=True)
        model.init_other_params(
            n_grid=self.config.grid_size,
            grid_lim=self.config.grid_lim,
            device=str(device),
        )
        model.gravitational_accelaration = wp.vec3(*self.config.gravity)
        solver = MPMWARPDiff()
        solver.initialize(
            particle_count,
            n_grid=self.config.grid_size,
            grid_lim=self.config.grid_lim,
            device=str(device),
        )
        material_parameters = {
            "material": self.config.material,
            "rpic_damping": self.config.rpic_damping,
            "grid_v_damping_scale": self.config.grid_v_damping_scale,
            "plastic_viscosity": self.config.plastic_viscosity,
            "softening": self.config.softening,
            "friction_angle": self.config.friction_angle,
        }
        for name in ("yield_stress", "hardening", "xi"):
            value = getattr(self.config, name)
            if value is not None:
                material_parameters[name] = value
        solver.set_parameters_dict(
            model, state, material_parameters, device=str(device)
        )
        if self.config.add_bounding_box:
            solver.add_bounding_box()
        boundary_diagnostics = self._add_controller_boundaries(
            solver, controller_grid, initial_grid, substeps, wp
        )

        simulated_grid, simulated_F = MPMDifferentiableSimulationTrail.apply(
            solver,
            state,
            model,
            substeps,
            self.config.sim_dt,
            total_substeps,
            initial_grid,
            zero_velocity,
            e_input,
            nu_input,
            density,
            selection,
            None,
            self.config.adjoint_max_abs,
            self.config.initial_position_grad_scale,
            str(device),
            True,
            0,
        )
        simulated_grid = torch.cat([initial_grid.unsqueeze(0), simulated_grid], dim=0)
        identity_F = torch.eye(3, device=device).expand(1, particle_count, 3, 3)
        simulated_F = torch.cat([identity_F, simulated_F], dim=0)
        simulated_metric = (
            simulated_grid - self.config.grid_lim * 0.5
        ) / scale_to_grid + center_m
        output = {
            "object_points_m": simulated_metric.unsqueeze(0),
            "E_pa": e_pa,
            "nu": nu,
            **boundary_diagnostics,
        }
        if gaussian_indices is not None:
            simulated_model = transform_points(
                simulated_metric.unsqueeze(0), batch["metric"]["world_to_model"]
            )[0]
            output["gaussian_xyz_model"] = simulated_model.unsqueeze(0)
            output["gaussian_indices"] = gaussian_indices.unsqueeze(0)
            world_to_model = batch["metric"]["world_to_model"][0, :3, :3]
            model_to_world = batch["metric"]["model_to_world"][0, :3, :3]
            deformation_model = (
                world_to_model.view(1, 1, 3, 3)
                @ simulated_F
                @ model_to_world.view(1, 1, 3, 3)
            )
            output["deformation_gradients_model"] = deformation_model.unsqueeze(0)
            output["deformed_gaussians"] = self._deform_gaussians(
                backend_output,
                gaussian_indices,
                simulated_model,
                deformation_model,
            )
        return output

    def _deform_gaussians(
        self,
        backend_output: Mapping[str, Any],
        indices: torch.Tensor,
        xyz_model: torch.Tensor,
        deformation_model: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Transport the selected Gaussian state with MPM x and F."""

        gaussians = backend_output["gaussians"]
        scale = gaussians["scale"][0, indices].float().exp()
        rotation = gaussians["rotation"][0, indices].float()
        rotation_matrix = _quaternion_to_matrix(rotation)
        covariance_initial = (
            rotation_matrix
            @ torch.diag_embed(scale.square())
            @ rotation_matrix.transpose(-1, -2)
        )
        covariance = (
            deformation_model
            @ covariance_initial.unsqueeze(0)
            @ deformation_model.transpose(-1, -2)
        )
        covariance = 0.5 * (covariance + covariance.transpose(-1, -2))
        covariance = covariance + self.config.covariance_epsilon * torch.eye(
            3, device=covariance.device
        )
        return {
            "xyz": xyz_model.unsqueeze(0),
            "covariance": covariance.unsqueeze(0),
            "feature": gaussians["feature"][0, indices].unsqueeze(0),
            "opacity": gaussians["opacity"][0, indices].unsqueeze(0),
            "indices": indices.unsqueeze(0),
        }

    def _select_gaussians(
        self, backend_output: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gaussians = backend_output["gaussians"]
        xyz = gaussians["xyz"][0]
        count = min(xyz.shape[0], self.config.max_particles)
        opacity = gaussians.get("opacity")
        if isinstance(opacity, torch.Tensor) and self.config.opacity_selection == "topk":
            scores = opacity[0].reshape(-1)
            indices = scores.topk(count).indices
        else:
            indices = torch.arange(count, device=xyz.device)
        return xyz[indices], indices

    def _metric_to_grid(
        self, points_m: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        center = points_m.detach().mean(dim=0)
        extent = (points_m.detach() - center).abs().max().clamp_min(1e-4)
        usable = self.config.grid_lim * self.config.grid_usable_fraction
        scale = usable / (2.0 * extent)
        grid = (points_m - center) * scale + self.config.grid_lim * 0.5
        return grid.contiguous().float(), center, scale

    def _align_to_observation(
        self, predicted_m: torch.Tensor, observed_m: torch.Tensor
    ) -> torch.Tensor:
        """Apply a detached isotropic similarity alignment for interaction."""

        predicted_center = predicted_m.detach().mean(dim=0)
        observed_center = observed_m.detach().mean(dim=0)
        predicted_radius = torch.linalg.vector_norm(
            predicted_m.detach() - predicted_center, dim=-1
        ).quantile(self.config.alignment_quantile).clamp_min(
            self.config.alignment_min_radius_m
        )
        observed_radius = torch.linalg.vector_norm(
            observed_m.detach() - observed_center, dim=-1
        ).quantile(self.config.alignment_quantile).clamp_min(
            self.config.alignment_min_radius_m
        )
        scale = (observed_radius / predicted_radius).clamp(
            self.config.alignment_scale_min, self.config.alignment_scale_max
        )
        return (predicted_m - predicted_center) * scale + observed_center

    def _add_controller_boundaries(
        self, solver, controllers, particles, substeps, wp
    ) -> dict[str, torch.Tensor]:
        per_gripper = self.config.controller_points_per_gripper
        total_points = controllers.shape[1]
        if total_points % per_gripper != 0:
            raise ValueError(
                f"Controller point count {total_points} is not divisible by {per_gripper}"
            )
        grippers = total_points // per_gripper
        centers = []
        minimum_distances = []
        initial_contact_counts = []
        for gripper in range(grippers):
            block = controllers[
                :, gripper * per_gripper : (gripper + 1) * per_gripper
            ]
            center = block.mean(dim=1)
            half_size = (block[0] - center[0]).abs().amax(dim=0)
            half_size = half_size + (
                self.config.controller_padding_cells
                * self.config.grid_lim
                / self.config.grid_size
            )
            distance = torch.linalg.vector_norm(
                particles - center[0].unsqueeze(0), dim=-1
            )
            minimum_distances.append(distance.min())
            initial_contact_counts.append(
                ((particles - center[0]).abs() < half_size).all(dim=-1).sum()
            )
            centers.append(center)
            solver.set_velocity_on_cuboid(
                center[0].detach().cpu().tolist(),
                half_size.detach().cpu().tolist(),
                [0.0, 0.0, 0.0],
            )

        def callback(step: int) -> None:
            frame = min(step // substeps, controllers.shape[0] - 2)
            fraction = (step % substeps) / float(substeps)
            for gripper, center in enumerate(centers):
                start = center[frame]
                end = center[frame + 1]
                point = start + fraction * (end - start)
                velocity = (end - start) / self.config.frame_dt
                param = solver.collider_params[1 + gripper]
                param.point = wp.vec3(*point.detach().cpu().tolist())
                param.velocity = wp.vec3(*velocity.detach().cpu().tolist())

        solver.step_callback = callback
        return {
            "controller_particle_min_distance_grid": torch.stack(
                minimum_distances
            ).min(),
            "controller_initial_contact_count": torch.stack(
                initial_contact_counts
            ).sum(),
        }


class DifferentiableMPM(nn.Module):
    """Run tracked-point and predicted-Gaussian MPM paths together.

    The tracked path provides correspondence-aware trajectory loss to E/nu.
    The Gaussian path provides Chamfer and dynamic-rendering gradients to both
    physics and geometry heads.
    """

    def __init__(self, config: EMPMSimulatorConfig | None = None):
        super().__init__()
        base = config or EMPMSimulatorConfig()
        self.tracked = EMPMDifferentiableSimulator(
            replace(base, particle_source="rollout")
        )
        self.gaussian = EMPMDifferentiableSimulator(
            replace(base, particle_source="gaussians")
        )

    def forward(
        self, backend_output: Mapping[str, Any], batch: Mapping[str, Any]
    ) -> dict[str, torch.Tensor]:
        tracked = self.tracked(backend_output, batch)
        gaussian = self.gaussian(backend_output, batch)
        output = dict(gaussian)
        output["tracked_object_points_m"] = tracked["object_points_m"]
        output["tracked_E_pa"] = tracked["E_pa"]
        output["tracked_nu"] = tracked["nu"]
        return output


# Compatibility name used by the first integration scripts.
DualPathEMPMSimulator = DifferentiableMPM
