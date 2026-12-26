"""Replay Deform360 with native EMPM boxes or dataset UMI pad constraints.

Run from the EMPM directory in the EMPM CUDA environment, with both the
parent repository and Deform360 on PYTHONPATH. The grid mode changes which
grid cells receive the native Dirichlet velocity. The grasp mode prescribes
the motion of locally attached particles around the unmodified MPM substep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import warp as wp
from phys_sim.diff_simulator.warp_mpm.mpm_solver_diff import (
    Dirichlet_collider,
    MPMModelStruct,
    MPMStateStruct,
)

from joint_training.data.deform360_grippers import load_deform360_grippers
from joint_training.empm_deform360 import Deform360EMPMInputs, install_deform360_contacts


CASES = (
    "053-squeezer/episode_3",
    "123-pipe-cleaner/episode_3",
    "126-jellyfish/episode_6",
    "127-pen-grip/episode_2",
    "130-stress-donut/episode_0",
)
EMPM_METRES_PER_UNIT = 5.0


@wp.struct
class PadGridBoundary:
    start_time: float
    end_time: float
    point: wp.vec3
    size: wp.vec3
    velocity: wp.vec3
    corners: wp.array3d(dtype=wp.vec3)
    contact_counts: wp.array(dtype=wp.int32)
    jaw_index: int


@wp.func
def separates_cell_and_pad(delta: wp.vec3, half_cell: float, u: wp.vec3, v: wp.vec3, axis: wp.vec3):
    cell_extent = half_cell * (wp.abs(axis[0]) + wp.abs(axis[1]) + wp.abs(axis[2]))
    pad_extent = wp.abs(wp.dot(u, axis)) + wp.abs(wp.dot(v, axis))
    return wp.abs(wp.dot(delta, axis)) > cell_extent + pad_extent + 1.0e-7 * wp.length(axis)


@wp.kernel(enable_backward=False)
def apply_pad_grid_velocity(
    time: float,
    dt: float,
    state: MPMStateStruct,
    model: MPMModelStruct,
    boundary: PadGridBoundary,
):
    x, y, z = wp.tid()
    if time < boundary.start_time or time >= boundary.end_time or boundary.size[0] <= 0.0:
        return
    step = wp.int(wp.round(time / dt))
    corner = boundary.corners[step, boundary.jaw_index, 0]
    u = (boundary.corners[step, boundary.jaw_index, 1] - corner) * 0.5
    v = (boundary.corners[step, boundary.jaw_index, 2] - corner) * 0.5
    center = corner + u + v
    delta = wp.vec3(float(x), float(y), float(z)) * model.dx - center
    half_cell = 0.5 * model.dx

    # Separating axes for a grid cell and a finite planar parallelogram.
    ex = wp.vec3(1.0, 0.0, 0.0)
    ey = wp.vec3(0.0, 1.0, 0.0)
    ez = wp.vec3(0.0, 0.0, 1.0)
    if (
        separates_cell_and_pad(delta, half_cell, u, v, ex)
        or separates_cell_and_pad(delta, half_cell, u, v, ey)
        or separates_cell_and_pad(delta, half_cell, u, v, ez)
        or separates_cell_and_pad(delta, half_cell, u, v, wp.cross(u, v))
        or separates_cell_and_pad(delta, half_cell, u, v, wp.cross(ex, u))
        or separates_cell_and_pad(delta, half_cell, u, v, wp.cross(ey, u))
        or separates_cell_and_pad(delta, half_cell, u, v, wp.cross(ez, u))
        or separates_cell_and_pad(delta, half_cell, u, v, wp.cross(ex, v))
        or separates_cell_and_pad(delta, half_cell, u, v, wp.cross(ey, v))
        or separates_cell_and_pad(delta, half_cell, u, v, wp.cross(ez, v))
    ):
        return

    # This is the same Dirichlet update as EMPM's native cuboid boundary.
    state.grid_v_out[x, y, z] = boundary.velocity
    if state.grid_m[x, y, z] > 0.0:
        wp.atomic_add(boundary.contact_counts, step, 1)


def pad_schedule(simulator, geometry, frame_substeps=None):
    corners = geometry["pad_corners_m"][:, geometry["valid_grippers"]]
    corners = (0.5 + corners.to(simulator.x_t.device) / EMPM_METRES_PER_UNIT).flatten(1, 2)
    if frame_substeps is not None:
        # A recorded frame can span a different number of stable MPM substeps.
        counts = torch.as_tensor(frame_substeps, device=corners.device, dtype=torch.long)
        if counts.shape != (len(corners) - 1,) or (counts < 1).any():
            raise ValueError("Expected one positive substep count per recorded interval")
        frames = torch.arange(len(counts), device=corners.device).repeat_interleave(counts)
        starts = counts.cumsum(0) - counts
        local_steps = torch.arange(len(frames), device=corners.device) - starts[frames]
        alpha = (local_steps / counts[frames]).to(corners.dtype)
        sampled = torch.lerp(corners[frames], corners[frames + 1], alpha[:, None, None, None])
        return torch.cat((sampled, corners[-1:])).contiguous()

    substeps = int(simulator.frame_dt / simulator.sim_dt)
    alpha = torch.arange(substeps, device=corners.device, dtype=corners.dtype) / substeps
    intervals = torch.lerp(
        corners[:-1, None], corners[1:, None], alpha[None, :, None, None, None],
    ).flatten(0, 1)
    return torch.cat((intervals, corners[-1:])).contiguous()


def install_pad_boundary(simulator, geometry):
    """Swap only the shape predicate in each existing jaw-boundary callback."""
    solver = simulator.mpm_solver
    scheduled = pad_schedule(simulator, geometry)[:-1]
    jaw_count = scheduled.shape[1]
    if len(solver.collider_params) != jaw_count + 1:
        raise ValueError("Expected the native support plane followed by one boundary per dataset jaw")
    corners_wp = wp.from_torch(scheduled, dtype=wp.vec3)
    counts = wp.zeros(len(scheduled), dtype=wp.int32, device=simulator.device)
    for slot in range(1, jaw_count + 1):
        native = solver.collider_params[slot]
        boundary = PadGridBoundary()
        # The native frame callback and contact gate still own these fields.
        boundary.start_time = native.start_time
        boundary.end_time = native.end_time
        boundary.point = native.point
        boundary.size = native.size
        boundary.velocity = native.velocity
        boundary.jaw_index = slot - 1
        boundary.corners = corners_wp
        boundary.contact_counts = counts
        solver.collider_params[slot] = boundary
        solver.grid_postprocess[slot] = apply_pad_grid_velocity
    return counts, scheduled


@wp.struct
class FingerPad:
    origin: wp.vec3
    edge_u: wp.vec3
    edge_v: wp.vec3
    normal: wp.vec3
    opening: float


@wp.struct
class ParticleGrasp:
    corners: wp.array3d(dtype=wp.vec3)
    touching: wp.array(dtype=wp.int32)
    held_jaw: wp.array(dtype=wp.int32)
    local_point: wp.array(dtype=wp.vec3)
    closed_gap: wp.array(dtype=wp.float32)
    attached_counts: wp.array(dtype=wp.int32)
    released_counts: wp.array(dtype=wp.int32)


@wp.func
def opposite_jaw(jaw: int):
    return jaw + 1 - 2 * (jaw % 2)


@wp.func
def finger_pad(corners: wp.array3d(dtype=wp.vec3), step: int, jaw: int):
    pad = FingerPad()
    pad.origin = corners[step, jaw, 0]
    pad.edge_u = corners[step, jaw, 1] - pad.origin
    pad.edge_v = corners[step, jaw, 2] - pad.origin
    pad.normal = wp.normalize(wp.cross(pad.edge_u, pad.edge_v))
    gap = wp.dot(corners[step, opposite_jaw(jaw), 0] - pad.origin, pad.normal)
    if gap < 0.0:
        pad.normal = -pad.normal
    pad.opening = wp.abs(gap)
    return pad


@wp.func
def pad_coordinates(position: wp.vec3, pad: FingerPad):
    offset = position - pad.origin
    uu = wp.dot(pad.edge_u, pad.edge_u)
    vv = wp.dot(pad.edge_v, pad.edge_v)
    uv = wp.dot(pad.edge_u, pad.edge_v)
    ru = wp.dot(pad.edge_u, offset)
    rv = wp.dot(pad.edge_v, offset)
    determinant = uu * vv - uv * uv
    return wp.vec3((ru * vv - rv * uv) / determinant, (rv * uu - ru * uv) / determinant,
                   wp.dot(offset, pad.normal))


@wp.func
def inside_pad_band(local: wp.vec3, distance: float):
    return local[0] >= 0.0 and local[0] <= 1.0 and local[1] >= 0.0 and local[1] <= 1.0 and wp.abs(local[2]) <= distance


@wp.func
def pad_position(pad: FingerPad, local: wp.vec3):
    return pad.origin + local[0] * pad.edge_u + local[1] * pad.edge_v + local[2] * pad.normal


@wp.kernel(enable_backward=False)
def detect_grasp_contacts(x: wp.array(dtype=wp.vec3), grasp: ParticleGrasp, step: int, distance: float):
    particle, jaw = wp.tid()
    local = pad_coordinates(x[particle], finger_pad(grasp.corners, step, jaw))
    if inside_pad_band(local, distance):
        wp.atomic_add(grasp.touching, jaw, 1)


@wp.kernel(enable_backward=False)
def prepare_grasp(
    x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), grasp: ParticleGrasp,
    step: int, jaw_count: int, distance: float, release_distance: float, dt: float,
):
    particle = wp.tid()
    held = grasp.held_jaw[particle]
    if held >= 0:
        opening = finger_pad(grasp.corners, step, held).opening
        grasp.closed_gap[particle] = wp.min(grasp.closed_gap[particle], opening)
        if opening - grasp.closed_gap[particle] > release_distance:
            grasp.held_jaw[particle] = -1
            wp.atomic_add(grasp.released_counts, step, 1)
            return
    else:
        best_gap = distance
        for jaw in range(jaw_count):
            # A grasp needs contact on both opposing pads of the same gripper.
            if grasp.touching[jaw] > 0 and grasp.touching[opposite_jaw(jaw)] > 0:
                pad = finger_pad(grasp.corners, step, jaw)
                next_pad = finger_pad(grasp.corners, step + 1, jaw)
                local = pad_coordinates(x[particle], pad)
                if next_pad.opening <= pad.opening + 1.0e-7 and inside_pad_band(local, distance):
                    if wp.abs(local[2]) <= best_gap:
                        held = jaw
                        best_gap = wp.abs(local[2])
                        grasp.local_point[particle] = local
                        grasp.closed_gap[particle] = pad.opening
        grasp.held_jaw[particle] = held

    if held >= 0:
        local = grasp.local_point[particle]
        here = pad_position(finger_pad(grasp.corners, step, held), local)
        there = pad_position(finger_pad(grasp.corners, step + 1, held), local)
        x[particle] = here
        v[particle] = (there - here) / dt


@wp.kernel(enable_backward=False)
def enforce_grasp(
    x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), grasp: ParticleGrasp, step: int, dt: float,
):
    particle = wp.tid()
    jaw = grasp.held_jaw[particle]
    if jaw >= 0:
        local = grasp.local_point[particle]
        here = pad_position(finger_pad(grasp.corners, step, jaw), local)
        there = pad_position(finger_pad(grasp.corners, step + 1, jaw), local)
        x[particle] = there
        v[particle] = (there - here) / dt
        wp.atomic_add(grasp.attached_counts, step, 1)


def install_particle_grasp(simulator, geometry, distance_m, *, release_distance_m=None, frame_substeps=None):
    """Attach grasped particles in the comparison harness, outside native EMPM."""
    solver = simulator.mpm_solver
    # The reference adapter adds the support plane first, then the native boxes.
    for name in ("collider_params", "grid_postprocess", "modify_bc"):
        setattr(solver, name, getattr(solver, name)[:1])
    scheduled = pad_schedule(simulator, geometry, frame_substeps)
    steps, jaws = scheduled.shape[0] - 1, scheduled.shape[1]
    particles = simulator.n_particles
    device = simulator.device
    grasp = ParticleGrasp()
    grasp.corners = wp.from_torch(scheduled, dtype=wp.vec3)
    grasp.touching = wp.zeros(jaws, dtype=wp.int32, device=device)
    grasp.held_jaw = wp.full(particles, -1, dtype=wp.int32, device=device)
    grasp.local_point = wp.zeros(particles, dtype=wp.vec3, device=device)
    grasp.closed_gap = wp.zeros(particles, dtype=wp.float32, device=device)
    grasp.attached_counts = wp.zeros(steps, dtype=wp.int32, device=device)
    grasp.released_counts = wp.zeros(steps, dtype=wp.int32, device=device)
    distance = distance_m / EMPM_METRES_PER_UNIT
    release_distance = distance if release_distance_m is None else release_distance_m / EMPM_METRES_PER_UNIT
    stock_step = solver.p2g2p_differentiable
    step = 0

    def step_with_grasp(model, state, next_state, dt, device="cuda:0"):
        nonlocal step
        grasp.touching.zero_()
        wp.launch(detect_grasp_contacts, dim=(particles, jaws),
                  inputs=[state.particle_x, grasp, step, distance], device=device)
        wp.launch(prepare_grasp, dim=particles,
                  inputs=[state.particle_x, state.particle_v, grasp, step, jaws, distance, release_distance, dt],
                  device=device)
        stock_step(model, state, next_state, dt, device=device)
        wp.launch(enforce_grasp, dim=particles,
                  inputs=[next_state.particle_x, next_state.particle_v, grasp, step, dt], device=device)
        step += 1

    solver.p2g2p_differentiable = step_with_grasp
    return grasp, scheduled


def check_final_grasp(simulator, grasp, schedule, prediction, target):
    held_jaw = wp.to_torch(grasp.held_jaw)
    held = held_jaw >= 0
    attached = wp.to_torch(grasp.attached_counts).view(len(target) - 1, -1)
    stats = {
        "frames_with_grasp": int(attached.any(dim=1).sum()),
        "average_grasped_particles": attached.float().mean().item(),
        "final_grasped_particles": int(held.sum()),
        "release_events": int(wp.to_torch(grasp.released_counts).sum()),
    }
    if held.any():
        jaws = held_jaw[held].long()
        local = wp.to_torch(grasp.local_point)[held]

        def anchored_position(pad_corners):
            origin, along_u, along_v = pad_corners[jaws].unbind(dim=1)
            u, v = along_u - origin, along_v - origin
            normal = torch.nn.functional.normalize(torch.linalg.cross(u, v, dim=-1), dim=-1)
            other = jaws + 1 - 2 * (jaws % 2)
            toward_other = (normal * (pad_corners[other, 0] - origin)).sum(dim=-1, keepdim=True)
            normal = torch.where(toward_other >= 0, normal, -normal)
            return origin + u * local[:, :1] + v * local[:, 1:2] + normal * local[:, 2:3]

        position = anchored_position(schedule[-1])
        velocity = (position - anchored_position(schedule[-2])) / simulator.sim_dt
        state = simulator.mpm_state
        position_error = (wp.to_torch(state.particle_x)[held] - position).norm(dim=-1).max().item()
        velocity_error = (wp.to_torch(state.particle_v)[held] - velocity).norm(dim=-1).max().item()
        if position_error > 1e-6 or velocity_error > 1e-3:
            raise RuntimeError("Grasped particle state does not follow its bound pad")
        stats["max_attachment_error_mm"] = position_error * EMPM_METRES_PER_UNIT * 1000
        delta_m = (prediction[-1] - prediction[0]) - (target[-1] - target[0])
        stats["final_held_motion_error_mm"] = delta_m[held].norm(dim=-1).mean().item() * 1000
        if (~held).any():
            stats["final_free_motion_error_mm"] = delta_m[~held].norm(dim=-1).mean().item() * 1000
    return stats


@wp.kernel(enable_backward=False)
def preserve_tangential_floor_velocity(
    time: float, dt: float, state: MPMStateStruct, model: MPMModelStruct, table: Dirichlet_collider,
):
    """Use the same support plane and retain velocity tangent to it."""
    x, y, z = wp.tid()
    if table.start_time <= time and time < table.end_time:
        offset = wp.vec3(float(x), float(y), float(z)) * model.dx - table.point
        if wp.dot(offset, table.normal) < 0.0:
            velocity = state.grid_v_out[x, y, z]
            state.grid_v_out[x, y, z] = velocity - wp.dot(velocity, table.normal) * table.normal


def compare(args):
    from phys_sim import InvPhyTrainerWarpMPM
    from phys_sim.engine import trainer_warp_mpm as native

    adapter = Deform360EMPMInputs(
        str(args.episodes), str(args.splits), False, args.contact_distance_mm / 1000,
        0.51, "jelly",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    cases = adapter.prepare(args.output / "inputs", tuple(args.cases), None)
    # Spring initialization and rendering are unused by both MPM rollouts.
    native.RealData.visualize_data = lambda *args, **kwargs: None
    native.save_ply_seq = lambda *args, **kwargs: None
    InvPhyTrainerWarpMPM._init_start = lambda *args, **kwargs: (None,) * 5
    install_deform360_contacts(InvPhyTrainerWarpMPM)
    surface_mode = "dataset_pad_grid" if args.surface_mode == "grid" else "dataset_particle_grasp"
    modes = ["box_75_mm", surface_mode]
    if args.floor_ablation:
        modes.extend(("grasp_slip_floor", "grasp_slip_floor_no_damping"))
    results = {"E_kPa": args.youngs_modulus_kpa, "nu": args.poisson_ratio,
               "contact_distance_mm": args.contact_distance_mm, "surface_mode": surface_mode,
               "modes": modes, "episodes": []}
    if args.surface_mode == "grid":
        results.update(surface_support="grid_cells_intersecting_dataset_pad", velocity_rule="native_dirichlet")
    else:
        results["velocity_rule"] = "particle_grasp_pad_velocity"
    for episode, case in zip(args.cases, cases, strict=True):
        name = case["case_name"]
        folder = args.output / "inputs" / name
        runtime = args.output / name
        runtime.mkdir(exist_ok=True)
        native.cfg.load_from_yaml("configs/mpm_config.yaml")
        native.cfg.case_name = name
        player = InvPhyTrainerWarpMPM(str(folder / "final_data.pkl"), str(runtime), pure_inference_mode=True)
        split = json.loads((folder / "split.json").read_text())
        target = player.object_points
        valid = player.object_visibilities & player.object_motions_valid
        geometry = load_deform360_grippers(
            args.episodes / episode, range(len(target)), expected_num_frames=len(target),
        )
        material = {"E": args.youngs_modulus_kpa / 1000, "nu": args.poisson_ratio}
        row = {"episode": episode, "frames": len(target), "grippers": len(geometry["valid_grippers"])}
        for mode in modes:
            particle_grasp = mode == "dataset_particle_grasp" or mode.startswith("grasp_slip_floor")
            with torch.no_grad():
                simulator = player.initialize_mpm(material, update_ctrl=not particle_grasp)
                if mode == "dataset_pad_grid":
                    counts, surface_schedule = install_pad_boundary(simulator, geometry)
                if particle_grasp:
                    grasp, surface_schedule = install_particle_grasp(
                        simulator, geometry, args.contact_distance_mm / 1000,
                    )
                if mode.startswith("grasp_slip_floor"):
                    simulator.mpm_solver.grid_postprocess[0] = preserve_tangential_floor_velocity
                if mode == "grasp_slip_floor_no_damping":
                    simulator.mpm_model.grid_v_damping_scale = 1.0
                prediction = native.inv_transform_points(simulator.advance_to(len(target) - 1), name)
                if not torch.isfinite(prediction).all():
                    raise RuntimeError(f"Non-finite rollout for {episode}, {mode}")
                error = (prediction - target).norm(dim=-1) * 1000
                start = split["test"][0]
                row[mode] = {
                    "tracking_mm": error[1:][valid[1:]].mean().item(),
                    "heldout_tracking_mm": error[start:][valid[start:]].mean().item(),
                    "final_tracking_mm": error[-1][valid[-1]].mean().item(),
                }
                if mode == "dataset_pad_grid":
                    assert surface_schedule.shape[0] == len(counts)
                    contacts = wp.to_torch(counts).view(len(target) - 1, -1)
                    row[mode]["frames_with_contact"] = int(contacts.any(dim=1).sum())
                    row[mode]["first_contact_transition"] = next(
                        (index for index, hit in enumerate(contacts.any(dim=1).tolist()) if hit), None,
                    )
                if particle_grasp:
                    row[mode].update(check_final_grasp(simulator, grasp, surface_schedule, prediction, target))
                torch.save(prediction.cpu(), runtime / f"{mode}.pt")
        results["episodes"].append(row)
        (args.output / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=CASES)
    parser.add_argument("--youngs-modulus-kpa", type=float, default=8.0)
    parser.add_argument("--poisson-ratio", type=float, default=0.3)
    parser.add_argument("--contact-distance-mm", type=float, default=3.0)
    parser.add_argument("--surface-mode", choices=("grid", "grasp"), default="grid")
    parser.add_argument("--floor-ablation", action="store_true",
                        help="With grasp mode, compare a slipping floor with and without grid damping")
    torch.set_num_threads(2)
    args = parser.parse_args()
    if args.floor_ablation and args.surface_mode != "grasp":
        parser.error("--floor-ablation requires --surface-mode grasp")
    compare(args)
