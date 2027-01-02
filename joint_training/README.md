# Unified dynamic model

The training stack is split into four independent class layers:

```text
joint_training/data/*       Dataset classes and UnifiedDataset
joint_training/dataloader.py UnifiedDataLoader
joint_training/model_wrapper.py UnifiedModelWrapper
joint_training/losses.py    UnifiedTrainingLoss
```

The model wrapper only orchestrates modules. Dataset discovery/collation,
simulation/rendering, and loss definitions do not live in the wrapper. Legacy
names (`UnifiedDynamicModel`, `PostMPMLossRouter`, and the functional loader
factory) remain as aliases during migration.

## Hydra composition

Like `self_play_drone`, joint training uses Hydra's Compose API rather than
`@hydra.main`, so torchrun arguments and the process working directory remain
under application control. `joint_training/engine.py` centralizes
`compose_cfg()` and `ModuleFactory`; leaf modules use trusted `_target_`
configs while runtime dependencies are passed explicitly.

```text
joint_training.main
  -> compose_cfg
  -> ModuleFactory.create_training_components
  -> Dataset classes -> UnifiedDataLoader
  -> perception backend -> DifferentiableMPM -> renderer -> UnifiedTrainingLoss
  -> UnifiedModelWrapper -> optimizer -> UnifiedTrainer
```

Inspect or override the graph:

```bash
python -m joint_training.main --cfg
python -m joint_training.main backend=physgm trainer.config.max_steps=10
python -m joint_training.main backend=splatt3r  # adapter source still required
```

On the A10 node, use `scripts/joint_training/run_hydra_train.sh`. Resolved
Hydra config is saved in every trainable-delta checkpoint for reproducibility.

Run the complete integration ladder with one command:

```bash
bash scripts/joint_training/run_integration_tests.sh
```

It runs unit tests, actual-data pytest, actual-model Docker pytest, and strict
three-step Hydra training. Logs and checkpoints are grouped under a timestamped
`outputs/integration/` directory. Individual stages can be disabled with
`RUN_UNIT_TESTS=0`, `RUN_ACTUAL_DATA_TESTS=0`, `RUN_ACTUAL_MODEL_TESTS=0`, or
`RUN_TRAINING_INTEGRATION=0`; change steps with `INTEGRATION_TRAIN_STEPS`.

## Shared EMPM with optional PhysGM

```bash
python -m joint_training.main config_name=empm_deform360 backend=disabled
python -m joint_training.main config_name=empm_deform360 backend=physgm
```

Both commands use the same data, tracked particles, differentiable EMPM, and
trajectory and Chamfer losses. With PhysGM off, the optimizer fits one `E` and
`nu` per sequence. With PhysGM on, the material head reads PhysGM features.
Set `mpm.gaussian_rollout=true` with PhysGM on to include the Gaussian rollout
and rendering losses. Set `+mpm.fixed_nu=0.3` to fix the Poisson ratio in either mode.

Select the MPM implementation independently of `backend`:

```bash
python -m joint_training.main config_name=empm_deform360 backend=physgm mpm=empm
python -m joint_training.main config_name=empm_deform360 backend=physgm mpm=empm_native
```

With `mpm.material_from=dataset`, E, nu, density and yield stress of each object come from `materials` in the config of
its dataset. Each of the four is used as it is, or is where the prediction of one value for every point starts:
`mpm.config.E_per_point`, `nu_per_point`, `density_per_point`, `yield_per_point`. The mean density of an object stays as
given, since motion tells E only over density. Both solvers take all four. `overfit5_per_particle_material` predicts them all.

`simulate(..., objects=...)` of `scene_mpm.py` takes the number of the object that each particle belongs to, up to
`SceneMPMConfig.max_objects` in a scene. Each object then moves on a grid of its own, with either solver, and pushes and
rubs the others where their surfaces meet (`meeting.py`). `bond_pa` is how hard each two of them stick together, and
`hold_s2` how firmly each is held in place. Both have a gradient. `share` may take the
place of the numbers: how much of each particle belongs to each object, which can be learned. Nothing predicts any of this yet.
`still` are points of the surroundings that never move, as of a table; they are not simulated and only push back.

`surroundings.py` makes both from what a dataset has: `objects_from_masks` lets the masks of all views vote for the object of
each point, which goes to the simulator as `rollout.object_numbers`, and `mpm.config.table=points` turns the support plane into
still points.

`mpm=empm` is the default, on the grid of the first frame (`mpm.config.total_lagrangian=false` for a
grid that moves along). It simulates batches in metres and seconds and knows
no dataset names: gravity, recorded frame intervals, the support plane and the
moving bodies (fingers, hands) arrive in `batch["scene"]`, which each dataset builds
(`data/scene.py`, `data/deform360_scene.py`, `data/empm.py`). What touches a
body moves with it as far as the material bears the pull: all of it when it never
yields, while dough shears next to the skin. The support stops the object and holds it by Coulomb friction. `postprocess.py` completes the object the same way for every
dataset: `particle_fill.py` adds the material that no camera saw, with closer and
proportionally smaller particles in parts thinner than `thin_below_m`, and
`rest_shape.py` finds how ropes and cloths that are first seen bent differ from their
straight or flat shape. Camera noise is removed by the dataset itself. `scene_mpm.py` holds the
solver and its gradients.

[CHANGES_FROM_EMPM.md](CHANGES_FROM_EMPM.md) lists what differs from EMPM, why, and what is still open.

`mpm=empm_native` keeps the released EMPM solver, its scaled coordinates and its
contact boxes for comparison (`empm_native_simulator.py`). It requires batch
size 1 on `cuda:0`. On a 12-frame check its gradient with respect to `E` was
about 1e-10 of the finite difference, so do not use it to train materials.

When comparing the native paths, use the same observed particles, controller
tracks, material values, and frame window. The upstream CUDA kernels use
floating-point atomic reductions, so repeated rollouts can differ in their
least significant bits.

Use `config_name=empm` with `datasets.empm.root` pointing to prepared EMPM
sequences for the shared training path on the original dataset.

## Upstream EMPM reference

Run in the EMPM environment with `hydra-core` installed. On a headless node,
run the command under `xvfb-run -a` for the original visualizations.

```bash
python -m joint_training.main config_name=empm_native_reference \
  empm_native.sequence_root=/path/to/processed/empm/sequences
```

The first five cases in the upstream experiment list use their own `split.json`
and `final_data.pkl`. Set `empm_native.max_samples=null` for every case. Fitted
parameters and the full native rollout are saved under `empm_native.output_dir`.
On an A10G, `empm_native.release_warp_tape=true` releases completed Warp states
after each native backward call so the next rollout can use that memory.

## Upstream EMPM reference on Deform360

```bash
python -m joint_training.main config_name=empm_deform360_reference \
  'empm_native.cases=[053-squeezer/episode_3]'
```

The adapter keeps the published track window and train/test boundary. Each
tracked jaw uses a native EMPM contact cuboid. The cuboid imposes velocity only
while its measured taxels are near the current simulated particles. An initially
touching jaw is anchored at the nearest initial object point. A distant jaw
starts at its measured position.
The tabletop clips use +Y as up and a configurable support plane at `y=-0.01 m`.
The plane is rasterized onto the nearest native EMPM grid layer.
Native fitting uses up to 35 frames, with a rollout over the contiguous clip.
Set `empm_native.max_iterations=1` to verify one optimizer step and rollout.

## Five-sample deterministic overfit

`config_name=overfit10` derives from the base Hydra graph and overrides only
dataset, loader, backend model config, optimizer, and trainer. It selects five
fixed episodes/views, disables shuffling, workers, AMP, TF32, weight decay,
dropout, stochastic pruning, and random Gaussian selection, then records the
last loss for every sample in `overfit_metrics.json`.

```bash
bash scripts/joint_training/run_overfit10.sh
```

Use `OVERFIT_STEPS` and `OVERFIT_TARGET_LOSS` to change the default 2000 steps
and 0.01 all-sample loss threshold.

An EMPM material head consumes PhysGM's image-conditioned physics outputs and
predicts residuals around `E=0.008 MPa`, `nu=0.3`. Its final E/nu layers are
zero-initialized, so an unfine-tuned model executes with safe EMPM defaults;
after dataset training it produces image-specific corrections without
per-object retraining. `E` is multiplied by `1e6` only at the Warp boundary.
The two residual heads use separate optimizer groups and gradient normalization.
The default forward path matches EMPM's internal convention: metric observations
are mapped with `x_sim = 0.5 + x_m / 5` into a unit grid, simulated with
`grid_size=100`, `frame_dt=0.01`, `sim_dt=0.001`, fixed particle volume `1e-5`,
gravity, sticky ground, and per-frame controller displacement as velocity, then
mapped back with `x_m = (x_sim - 0.5) * 5`. This is EMPM-compatible rather than
an SI-internal MPM. Trajectory and Chamfer losses remain metric after inversion.
The joint Deform360 path uses the same jaw tracks, per-frame contact check,
native `csize=0.015`, and default controller `vscale=100`. Padded grippers do
not contribute any boundary velocity.
The direct parameter centers correspond to EMPM's default approximately
`E=0.008 MPa`, `nu=0.3` initial guess.
The deterministic profile also caches each sample's initial opacity-selected
particle indices so head updates cannot discontinuously change the MPM object.

`config_name=overfit5_learned_material` predicts E for every point of five
Deform360 objects at once, with the losses of `CHANGES_FROM_EMPM.md`, section 8.
`run_score_overfit.sh` then scores a checkpoint in the frames it was trained on
and in those that follow, and draws the learned E over the photos:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 bash scripts/joint_training/run_hydra_train.sh config_name=overfit5_learned_material
```

```bash
bash scripts/joint_training/run_score_overfit.sh --checkpoint outputs/overfit5_learned_material/last.pt
```

For a Deform360 geometry reference, set
`mpm.config.gaussian_initialization=observed_depth`. It locates foreground
Gaussian pixels using the input-view masks and their first-frame observed
depths. The rollout still uses PhysGM's appearance and material outputs.
Use the next-frame Chamfer when comparing this reference.

## Per-step validation

`PipelineValidator` runs at every module boundary and optimizer step. It checks
real batch ranges, Gaussian count and physics variances, MPM trajectory bounds,
E/nu, det(F), covariance PSD, RGBA range and temporal change, scalar losses,
all trainable gradients, and an actual parameter update. Stage metrics are
included in every trainer JSON log line. The strict validator is selected by
the Hydra `validator=strict` config group.

Actual downloaded data has a separate pytest integration marker:

```bash
DEFORMABLE_DATA_ROOT=/home/ubuntu/data/deformable-baselines \
  pytest -m actual_data tests/integration/test_actual_unified_data.py
```

It loads three real samples from each of PhysAssets, EMPM, and prepared
Deform360, iterates nine homogeneous batches, checks source supervision, camera
and image contracts, and requires moving/aligned Deform360 windows. Machines
without the external datasets skip these tests rather than fabricating inputs.

Wrapper-specific unit tests additionally cover exact module call order,
label-only MPM/renderer skipping, inference without loss, geometry/physics/frozen
gradient routing, repeated-forward state isolation, state-dict roundtrip, and
invalid MPM output rejection. The A10 trainer logs allocated/reserved/peak GPU
memory every step; a three-step real run stabilized near 3.05 GiB allocated and
3.68 GiB reserved rather than growing each step.

Released-model integration tests use a separate `actual_model` marker and the
PhysGM/EMPM Docker image:

```bash
bash scripts/joint_training/run_actual_model_tests.sh
```

They load the released checkpoint, require exact key compatibility, verify
finite and deterministic PhysGM Gaussian/physics outputs, repeat EMPM rollouts
to detect retained state, and render the repeated deformed Gaussian sequence.

## Loss composition

`UnifiedTrainingLoss` contains no task-specific formula. Hydra injects four
independent component modules:

- `TrackedTrajectoryLoss`
- `ChamferTrajectoryLoss`
- `DynamicRenderingLoss` (RGB and opacity)
- `PhysicsLabelLoss` (material, E, and nu)

Each component returns named scalar tensors; the unified loss only checks for
duplicate names and applies configured weights. This makes loss ablations and
future RL reward/objective modules independently swappable.

Each loss is also its own Hydra config group:

```text
trajectory_loss/tracked.yaml
chamfer_loss/symmetric.yaml
rendering_loss/mse_opacity.yaml
perceptual_loss/lpips.yaml
physics_loss/labels.yaml
loss_weights/joint.yaml
loss/unified.yaml
```

The root defaults package these configs under `loss.components.*`; no component
class is hard-coded by the unified loss.

Deform360 preparation now slices `mask_refined.h5` to the same hosted frame
window as RGB and trajectories. Dynamic RGB MSE is object-mask normalized,
opacity uses the real mask, and LPIPS is an independent component. Prefetch its
offline VGG weights once with `scripts/joint_training/prefetch_lpips.sh`.

## Configuration authority

Experiment policy is owned by Hydra rather than module literals. The root
config shares image size, rollout length, frame dt, camera clipping planes, and
render background through interpolation. Module configs own dataset sampling,
MPM material/discretization/alignment/contact/adjoint settings, renderer mode,
loss definitions and stabilization, optimizer settings, head-specific clipping,
and runtime validation thresholds. Constants left in Warp kernels are numerical
scheme or constitutive-model definitions, not experiment choices.

`UnifiedModelWrapper` is the target architecture. It always applies trajectory
and image losses to outputs produced after `DifferentiableMPM`:

```text
unified batch
  -> configurable geometry backend (PhysGM or Splatt3R)
  -> common Gaussian + material/E/nu contract
  -> differentiable MPM
  -> optional dynamic Gaussian renderer
  -> trajectory loss + dynamic rendering loss
```

Select the geometry implementation with `geometry_backend: physgm` or
`geometry_backend: splatt3r`; reference configs live in
`configs/joint_training/model_*.yaml`. `PhysGMBackend` adapts the released
model. `Splatt3RBackend` accepts an injected Splatt3R module returning
`gaussians` and `global_features`, then attaches `CommonPhysicsHead`.

`UnifiedTrainingLoss` rejects active trajectory or dynamic-rendering supervision
when no MPM output exists. This prevents accidentally substituting the
released PhysGM static reconstruction loss for the requested post-MPM loss.

The repository does not yet vendor Splatt3R. Its native forward returns two
per-view prediction dictionaries and hides decoder features, so a checkout-
specific input/output shim is still required before loading its checkpoint.

The EMPM differentiable Warp core is vendored in `joint_training/empm_mpm` and
connected by `EMPMDifferentiableSimulator`. The initial integration supports:

- tracked Deform360 points for isolating E/nu trajectory gradients;
- opacity-selected PhysGM Gaussians for post-MPM Chamfer and rendering losses;
- Deform360 controller taxel trajectories as moving cuboid boundaries;
- gradients to the PhysGM physics and Gaussian heads.

`DualPathEMPMSimulator` runs both tracked points and predicted Gaussians. The
tracked path supplies correspondence-aware displacement loss; the Gaussian
path supplies Chamfer and dynamic-rendering losses. Both paths share the same
predicted E/nu and controller trajectory, so their gradients combine in one
backward pass.

`PhysGMDynamicRenderer` consumes deformed Gaussians already produced by MPM.
`DifferentiableMPM` returns per-frame deformation gradients and internally
applies `Sigma_t = F Sigma_0 F^T`; rendering gradients for both position and
deformation are seeded back into the Warp tape.

Actual A10 smoke commands:

```bash
# E/nu -> EMPM -> tracked trajectory loss
PHYSGM_GPU=0 bash scripts/physgm/run_physgm_empm_smoke.sh

# 3DGS + E/nu -> EMPM -> Chamfer + dynamic rendering loss
PHYSGM_GPU=0 PHYSGM_EMPM_DYNAMIC=1 \
  bash scripts/physgm/run_physgm_empm_smoke.sh
```

## Earlier static wrapper

`UnifiedPhysGMModel` is the training-facing model. It owns the upstream PhysGM
module and accepts the complete unified batch rather than only PhysGM tensors.

```text
unified batch
  -> PhysGM: Gaussians, material, E, nu, target-view renderings
  -> optional simulator: predicted object trajectory
  -> loss router: rendering / physics-label / trajectory supervision
```

The wrapper withholds `test_images` from PhysGM. PhysGM still renders target
views from `test_intr` and `test_c2ws`, but its original unconditional physics
losses cannot train on placeholder labels. `UnifiedLossRouter` computes losses
using `supervision.has_rendering` and `supervision.has_physics_label`.

An EMPM/MPM module can be attached through `simulator`. It receives both the
PhysGM output and the complete unified batch, including metric transforms,
controller trajectories, and object trajectories. Trajectory loss routing is
the next implementation stage.

Run the actual A10G integration smoke with:

```bash
PHYSGM_GPU=0 bash scripts/physgm/run_unified_wrapper_smoke.sh
```
