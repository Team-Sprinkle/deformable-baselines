"""Connect the EMPM submodule's unmodified Warp kernels and adjoint."""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import torch


@lru_cache(maxsize=None)
def load_upstream_mpm(source_root: Path):
    import warp as wp

    source = source_root / "phys_sim" / "diff_simulator" / "warp_mpm"
    names = ("warp_utils", "mpm_data_structure", "mpm_utils", "mpm_solver_diff", "interface")
    if not all((source / f"{name}.py").is_file() for name in names):
        raise FileNotFoundError(f"Missing EMPM Warp sources in {source}. Initialize the empm submodule.")

    # Upstream uses bare sibling imports. Keep them isolated from the batched
    # implementation while preserving module identity for Warp's JIT.
    package_name = f"{__package__}._upstream_warp_mpm_{load_upstream_mpm.cache_info().currsize}"
    package = ModuleType(package_name)
    package.__path__ = [str(source)]
    sys.modules[package_name] = package
    previous_modules = {name: sys.modules.get(name) for name in names}
    previous_path = sys.path[:]
    loaded = {}
    try:
        for name in names:
            qualified_name = f"{package_name}.{name}"
            spec = importlib.util.spec_from_file_location(qualified_name, source / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[qualified_name] = sys.modules[name] = loaded[name] = module
            spec.loader.exec_module(module)
    finally:
        sys.path[:] = previous_path
        for name, previous in previous_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    structures = loaded["mpm_data_structure"]
    original_solver = loaded["mpm_solver_diff"].MPMWARPDiff

    class UpstreamSolver(original_solver):
        def __init__(self, substeps: int, capture_deformation: bool):
            super().__init__()
            self.substeps = substeps
            self.capture_deformation = capture_deformation
            self.step_callback = None
            self.sampled_deformation = []
            self.sample_at_frame_end = False

        def set_jaw_schedule(self, initial_centers, half_sizes, velocities, *, update):
            self.velocities = velocities.cpu().tolist()
            self.half_sizes = half_sizes
            self.width_frame = -1
            self.sampled_deformation.clear()
            centers = initial_centers.cpu().tolist()
            if not update:
                self.first_jaw = len(self.collider_params)
                for center in centers:
                    self.set_velocity_on_cuboid(center, wp.vec3(), (0., 0., 0.))
            else:
                for jaw, center in enumerate(centers, start=self.first_jaw):
                    self.collider_params[jaw].point = wp.vec3(*center)

        def p2g2p_differentiable(self, mpm_model, mpm_state, next_state, dt, device="cuda:0"):
            step = round(self.time / dt)
            frame = step // self.substeps
            if frame != self.width_frame:
                widths = self.half_sizes[step] if self.half_sizes.ndim == 3 else self.half_sizes
                for jaw, (width, velocity) in enumerate(
                    zip(widths.cpu().tolist(), self.velocities[frame], strict=True),
                    start=self.first_jaw,
                ):
                    collider = self.collider_params[jaw]
                    collider.size = wp.vec3(*width)
                    collider.velocity = wp.vec3(*velocity)
                self.width_frame = frame
            # Upstream advances cuboid centers inside its boundary callback.
            super().p2g2p_differentiable(mpm_model, mpm_state, next_state, dt, device=device)
            sample_step = self.substeps - 1 if self.sample_at_frame_end else 0
            if self.capture_deformation and step % self.substeps == sample_step:
                self.sampled_deformation.append(wp.to_torch(next_state.particle_F_trial).detach().clone())

        def advance_frames(self, state, model, frames, dt, device):
            """Collect the end-of-frame states, as upstream advance_to does."""
            positions = []
            for _ in range(frames):
                for _ in range(self.substeps):
                    next_state = state.partial_clone(requires_grad=False)
                    self.p2g2p_differentiable(model, state, next_state, dt, device=device)
                    state = next_state
                positions.append(wp.to_torch(state.particle_x))
            return torch.stack(positions)

        def take_deformation(self):
            if not self.sampled_deformation:
                return None
            deformation = torch.stack(self.sampled_deformation)
            self.sampled_deformation.clear()
            return deformation

    return (
        loaded["interface"].MPMDifferentiableSimulationTrail,
        structures.MPMModelStruct,
        structures.MPMStateStruct,
        UpstreamSolver,
    )
