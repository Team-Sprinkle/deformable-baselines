"""The released EMPM solver behind the unified interface, kept for comparison.

This is the original behaviour: its 5 m coordinate box, displacement-scaled hand
velocities, 75 mm contact cubes and, for Deform360, the 3 mm contact gate. New
contact work belongs in ``scene_mpm`` and the dataset adapters, not here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .empm_contacts import (
    DEFORM360_PADDED_POINT_M,
    EMPM_CONTACT_HALF_WIDTH,
    deform360_jaw_taxels,
    deform360_jaw_tracks,
    deform360_table_point,
    jaw_contact_mask,
)
from .empm_simulator import EMPMDifferentiableSimulator, EMPMSimulatorConfig


@dataclass(frozen=True)
class NativeEMPMSimulatorConfig(EMPMSimulatorConfig):
    """Settings of the released solver, in its own scaled coordinates."""

    grid_size: int = 100
    grid_lim: float = 1.0
    frame_dt: float = 0.01
    sim_dt: float = 1e-3
    empm_coordinate_scale_m: float = 5.0
    fixed_particle_volume: float = 1e-5
    controller_velocity_mode: str = "empm_displacement"
    empm_controller_velocity_scale: float = 100.0
    material: str = "jelly"
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.8)
    rpic_damping: float = 0.0
    grid_v_damping_scale: float = 0.98
    plastic_viscosity: float = 0.0
    softening: float = 0.1
    friction_angle: float = 25.0
    controller_points_per_gripper: int = 768
    controller_padding_cells: float = 1.0
    deform360_contact_distance_m: float = 0.003
    deform360_support_y_m: float = -0.01
    E_mpa_bias: float = 0.008
    E_mpa_min: float = 1e-6
    E_mpa_max: float = 1.0
    native_source_root: str = str(Path(__file__).resolve().parents[1] / "empm")

    def build(self) -> "NativeEMPMSimulator":
        return NativeEMPMSimulator(self)

    def _validate_solver(self) -> None:
        if self.controller_velocity_mode not in {"metric_per_second", "empm_displacement"}:
            raise ValueError("Unknown controller_velocity_mode")
        positive = (
            self.grid_size, self.grid_lim, self.frame_dt, self.sim_dt, self.empm_coordinate_scale_m,
            self.fixed_particle_volume, self.empm_controller_velocity_scale, self.deform360_contact_distance_m,
        )
        if min(positive) <= 0:
            raise ValueError("Original EMPM scales must be positive")


class NativeEMPMSimulator(EMPMDifferentiableSimulator):
    """One sequence at a time through the unmodified upstream kernels."""

    def __init__(self, config: NativeEMPMSimulatorConfig | None = None):
        super().__init__(config or NativeEMPMSimulatorConfig())
        self._runtime = None

    def _rollout(self, initial_metric, point_mask, e_pa, nu, frames, batch, *, needs_deformation, yield_stress=None, viscosity=None, density=None):
        if yield_stress is not None:
            raise ValueError("The original solver does not take known_materials")
        import warp as wp

        from .empm_upstream import load_upstream_mpm

        batch_size, particle_count = initial_metric.shape[:2]
        device = initial_metric.device
        if batch_size != 1:
            raise ValueError("Original EMPM requires dataloader.batch_sizes.<dataset>=1. Use mpm=empm for larger batches.")
        if device != torch.device("cuda:0"):
            raise ValueError("Original EMPM requires cuda:0. Select the physical GPU with CUDA_VISIBLE_DEVICES.")
        wp.set_mempool_enabled(str(device), True)
        wp.set_mempool_release_threshold(str(device), 0)
        trail, model_type, state_type, solver_type = load_upstream_mpm(Path(self.config.native_source_root).resolve())
        native_inference = not torch.is_grad_enabled()
        controller_values = batch["rollout"]["controller_points_m"]
        target_tensor = batch["rollout"]["object_points_m"][:, :frames]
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
            # The upstream Deform360 input adapter chooses a measured taxel
            # in metric coordinates on CPU, then anchors it in the native grid.
            controller_tracks, _, initial_jaw_gap = deform360_jaw_tracks(
                controller_tracks.detach().cpu(), target_tensor[:, 0].detach().cpu(),
                self.config.controller_points_per_gripper,
            )
            controller_tracks = controller_tracks.to(device)
            recorded_jaws = (controller_tracks[0, 0] != DEFORM360_PADDED_POINT_M).any(dim=-1)
            native_half_sizes = recorded_jaws[:, None].expand(-1, 3).to(initial_packed.dtype) * EMPM_CONTACT_HALF_WIDTH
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
        if point_mask is not None:
            volume.masked_fill_(~point_mask.flatten(), 0.0)
        density = torch.full(
            (total_particles,), self.config.density, device=device, dtype=torch.float32
        )
        selection = torch.ones(total_particles, device=device, dtype=torch.bool)
        grid_shape = self.config.grid_size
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
            solver = solver_type(substeps, needs_deformation)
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
            if point_mask is not None:
                wp.copy(state.particle_vol, wp.from_torch(volume, dtype=wp.float32))
                state.reset_density(tensor_density=density, device=str(device), update_mass=True)
        solver.time = 0.0
        original_step = solver.p2g2p_differentiable
        controller_step = original_step
        contact_half_sizes = native_half_sizes
        if jaw_taxels_sim is not None:
            contact_half_sizes, controller_step = self._schedule_deform360_contacts(
                solver, jaw_taxels_sim, initial_sim, native_half_sizes, substeps, point_mask=point_mask,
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
            point_mask=point_mask,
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
            else:
                # The upstream scalar E interface expects MPa, the shared
                # interface carries Pa.
                solver.sample_at_frame_end = False
                simulated = trail.apply(
                    *trail_inputs, e_pa[0] / 1e6, nu[0], density, selection,
                    None, str(device), torch.is_grad_enabled(), 0,
                )
                simulated_F = solver.take_deformation()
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
        deformation = None
        if needs_deformation:
            identity = torch.eye(3, device=device).expand(1, total_particles, 3, 3)
            deformation = torch.cat([identity, simulated_F], dim=0).view(
                frames, batch_size, particle_count, 3, 3
            ).permute(1, 0, 2, 3, 4).contiguous()
        return simulated_metric, deformation, {
            "substeps_per_frame": torch.tensor(float(substeps), device=device),
            "effective_sim_dt": torch.tensor(self.config.sim_dt, device=device),
            "particle_volume_sim": torch.tensor(self.config.fixed_particle_volume, device=device),
            **boundary_diagnostics,
        }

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

    def _schedule_deform360_contacts(self, solver, taxels, initial_points, native_widths, substeps, *, point_mask=None):
        import warp as wp

        frames = taxels.shape[1] - 1
        step_widths = native_widths.new_zeros((frames * substeps, *native_widths.shape))
        threshold = self.config.deform360_contact_distance_m / self.config.empm_coordinate_scale_m
        step = solver.p2g2p_differentiable
        active_frame = 0

        def register_frame(frame, points):
            if point_mask is not None:
                points = torch.where(point_mask[..., None], points, points[:, :1])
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
        point_mask: torch.Tensor | None = None,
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
        solver.set_jaw_schedule(start_centers.detach(), widths, frame_velocities.detach(), update=not register)
        distances = torch.cdist(particles, start_centers)
        contact = (
            (particles[None] - start_centers[:, None]).abs()
            < half_sizes[:, None]
        ).all(dim=-1)
        if point_mask is not None:
            contact = contact & point_mask.flatten()[None]
        return {
            "controller_particle_min_distance_m": distances.min(),
            "controller_initial_contact_count": contact.sum(),
        }
