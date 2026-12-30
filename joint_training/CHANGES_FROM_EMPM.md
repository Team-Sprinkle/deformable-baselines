# What our simulator changes from EMPM

Compared with the released code (`empm/`) and the paper ([arXiv 2601.17251](https://arxiv.org/abs/2601.17251)).
Every change is one rule for all datasets and objects, except what the last section lists. "In the paper: no" means that the paper does not mention it.

| # | Change | Where | In the paper | In the released code | Novelty |
|---|---|---|---|---|---|
| [1](#1-a-hand-pulls-no-harder-than-the-material-bears) | A hand pulls no harder than the material bears | `scene_mpm.py`: `pulled`, `mark_touched` | no | no, nodes take the hand's velocity | candidate |
| [2](#2-a-solid-resists-more-the-more-it-is-crushed) | A solid resists more the more it is crushed | tried, **not in the code** | no | no, `lam * J * (J - 1)` | none, textbook idea |
| [3](#3-material-hidden-by-a-hand-or-gripper) | Material hidden by a hand or gripper is restored | `particle_fill.py`: `restore_hidden_volume` | no | not checked | candidate |
| [4](#4-natural-shape-of-ropes-and-cloths) | Ropes and cloths first seen bent get their natural shape | `rest_shape.py` | no, starts from the first frame | not checked | candidate |
| [5](#5-underside-and-inside) | Underside and inside are filled | `particle_fill.py`: `hidden_underside`, `_Voxels` | only "densification" | not checked | unlikely |
| [6](#6-engineering) | Batches, real units, gradients in segments, recorded GPU commands | `scene_mpm.py` | no | no | none, engineering |
| [7](#7-stress-goes-through-the-weights) | Stress and velocity gradient go through the weights, not their slopes | `scene_mpm.py`: `teams_to_grid`, `grid_to_particles` | no | no, weight slopes | none, MLS-MPM of Hu et al. 2018 |
| [8](#8-material-of-every-point-and-initial-velocity) | E and nu of every point from its pixel, shared among neighbours; the object starts with the velocity it has | `empm_simulator.py`: `EMPMMaterialHead`; `postprocess.py`: `shared`, `spread` | not checked | the solver keeps E and nu per particle | not checked |

**Candidate** means only that EMPM does not have it. Related work beyond EMPM has not been searched, so none of
these may be called new yet.

## 1. A hand pulls no harder than the material bears

What touches a body moves with it. The pull is limited by the yield stress and the viscous resistance of the
material, in the share of the grid node that touches the body. Cloth and rope never yield and follow entirely;
dough shears next to the skin and stretches between the hands. No case distinguishes them.

Second-half error on the EMPM dough: 57.0 mm, torn, to 34.2 mm, whole. Elastic objects unchanged.

## 2. A solid resists more the more it is crushed

Fixed-corotated elasticity resists less and less below half the volume, so a particle can be crushed to nothing.
The trial added `(J - 1)^3 / J` to the pressure for J < 1. That leaves stretch and small strains the same. Laws that
resist collapse without bound, such as neo-Hookean ones, are standard; this is for stability only.

**Not in the code: it failed.** It blew up the EMPM pita (14.1 to 330 mm) and did not save the climbing rope, whose
particles break when stretched, not when crushed. Change 7 is what cured it.

## 3. Material hidden by a hand or gripper

What a hand or gripper holds is hidden from the cameras, so the object was thin and tore where it is pulled.
Within 1 cm of a body the material is raised to the object's typical amount.

Silk rope 29.7 to 24.6 mm; mean over 21 Deform360 clips 19.52 to 19.26 mm. Three clips get 0.3 to 0.6 mm worse.

## 4. Natural shape of ropes and cloths

A rope that lies in a curve is a straight rope held by friction. Thin parts are taken as bent from straight or
flat, by the shape around each point only. `kept_bend` is the share of the first bend that is permanent.

## 5. Underside and inside

Cameras above the table miss the underside. It is mirrored about the height of the outline and never reaches
below the table. Enclosed space is filled, as PhysGaussian does with rays through the density of its Gaussians.

- Only EMPM's cameras all look from above. 13 of the 41 of Deform360 look up through the transparent table, so its points
  include the underside. A second one had been added, which made ropes twice as thick.
- A gap between points is closed up to twice the distance at which the points around it stand, not up to 12 mm: a
  crumpled net had become a solid slab, and its folds stuck together.

| second-half error, mm | before | now |
|---|---|---|
| 96 random Deform360 clips, one material for all, mean | 64.2 | 52.4 |
| the same, median | 21.4 | 22.1 |
| 75 of them whose points lie on the object in the photo, mean | 41.9 | 27.5 |
| 21 Deform360 clips, materials chosen again | 19.1 | 19.5 |
| 6 EMPM clips | 25.3 | 25.2 |

E now fits the thing better: the nylon rope went from 2.7 to 27 MPa. A net whose points stand 8 mm apart still becomes
a slab, because the points do not tell a hole from a gap. The squirrel among the random clips blows up in some runs.

## 6. Engineering

Batches in metres and seconds, and gradients by replaying segments. For speed, with the same results:

- Substeps are recorded once and sent to the GPU together.
- The search for the part of a hand that touches stops as soon as one of its planes gives the answer. EMPM hands
  have about 50 parts of 64 planes.
- Teams of 32 GPU threads add up their particles among themselves, and one of them writes to the grid. Threads that
  wait to add to the same node took 90% of that step.
- The grid covers only the surroundings of the object, anew for every frame. This matters with many scenes at once.
- Neighbours for the filling and the natural shape are summed by one GPU thread for each point.
- What depends only on how a scene starts is computed once and used again for the same start (`reuse.py`).
- Without gradients only positions are kept.

For accuracy, not speed: the rotation of the deformation comes from Newton's iteration. Against exact values Warp's SVD is
off by 1e-3 at 20% strain and 1e-2 at 60%, the iteration by less than 1e-6. EMPM uses the SVD.

- The balance of the first frame is solved for every scene by itself, and scenes that are done are left out.

64 scenes at once on one A10G, all different, about 5 s each: 0.13 s per scene for the silk rope, 0.21 s for the
necktie and 0.25 s for the 001-rope. The goal for RL is 0.1 s.

Tried without success: fewer particles inside thick bodies (other results), 32 particles summed by one thread for each
node (slower), sums in memory shared by a block (slower), and ordering the particles anew for every frame (no gain). 5 mm particle spacing
blew up the climbing rope before change 7 and makes thin objects thicker.

`scripts/joint_training/golden_check.py` compares motion, gradients and time with a trusted version in half a minute.

The way back is recorded in the same way, one recording for 32 substeps there and back, and what goes from particles to
the grid is added up by teams there too. For 0.63 s of motion it takes 1.1 s instead of 3.7 s for the 001-rope, 1.4
instead of 4.5 s for the fur and 3.4 instead of 5.7 s for the bear, with the same gradients. Five objects of a batch now fit in 22 GB, because LPIPS
goes through 16 images at a time.

## 7. Stress goes through the weights

With slopes of the weights, a node that hardly belongs to a stretched particle gets much of its force and next to
none of its mass. In the climbing rope one particle stretched 3.5 times next to the gripper drove such a node to
93,000 m/s when it entered a new cell. With the weights themselves the force vanishes with the mass.

The time step can be half as long again since (`cfl` 0.45 instead of 0.3). At 0.6 the EMPM pita blows up in some runs;
at 0.45 it did not in 20, and none of the 27 clips did in three.

| second-half error, mm | before | now |
|---|---|---|
| 21 Deform360 clips | 19.29 | 19.11 |
| 6 EMPM clips | 25.53 | 25.33 |
| silk rope | 24.6 | 25.9 |
| yellow cloth | 41.5 | 38.8 |
| belt | 21.5 | 22.5 |

Two materials were chosen anew: the silk rope is stiffer, because it tore at the gripper, and the yellow cloth slides
more easily. The others were chosen with the old transfer. No stiffness fits the tulle. Why single particles next to a
gripper stretch so much is open.

## 8. Material of every point, and initial velocity

`E_per_point` and `nu_per_point` in `mpm/empm.yaml` are switched on their own, both off by default. A small network
reads them from PhysGM's features of the pixel that shows the point. The values go to a 10 mm grid with the solver's
splines and back, so that neighbours depend on each other. Added particles take the mean of the 8 nearest points.
The stiffest particle of each object sets its time step.

A clip cut out of the middle of a motion starts with the velocity between the frame before it and its first frame.

Five Deform360 objects trained together, 20 frames, 500 steps of one object each, nu 0.3:

| trajectory loss | start | one E | E of every point, and velocity |
|---|---|---|---|
| 001-rope | 0.061 | 0.061 | 0.032 |
| climbing rope | 0.057 | 0.047 | 0.035 |
| bear | 0.080 | 0.079 | 0.052 |
| necktie | 0.040 | 0.036 | 0.028 |
| fur | 0.095 | 0.098 | 0.082 |

In the 20 frames after those, the error of four of them fell too: 5.2 to 3.5, 6.3 to 5.3, 7.0 to 5.9 and 11.6 to 7.8 mm;
the bear was not measured. The learned E spans 2 kPa to 10 MPa within one object, so it is no material constant. What is
left lies within 2 cm of the gripper, where E changes little. nu of every point has not been trained yet.

### How far neighbours may differ

Without a cost, E of single points went on rising to the limit of 40 MPa, while no object fits a single E above 1 MPa
better than one below. Two losses (`MaterialRegularityLoss`), the same for every object, with E in Pa and nu:

- neighbours: mean of (4 cm / d) (|d ln E| + |d nu| / 0.1) over pairs of points d < 2 cm apart, times 0.01
- size: mean of (log10(E / 0.2 MPa))^2 + ((nu - 0.3) / 0.1)^2, times 0.002

Five objects at once, 200 updates each. The weights are those of neighbours and size:

| | none | shared over 4 cm instead | 0.005, 0.002 | 0.025, 0.01 | 0.025, 0.002 | **0.01, 0.002** |
|---|---|---|---|---|---|---|
| photos | wrong | wrong | wrong | wrong | right | right |
| trajectory loss, 0.068 at the start | 0.042 | 0.051 | 0.045 | 0.053 | 0.053 | 0.049 |
| error in the 20 frames seen, mm | 2.4 | 3.2 | 2.6 | 3.1 | 3.2 | 2.9 |
| error in the next 20 frames, mm | 5.4 | 6.4 | 5.8 | 6.0 | 6.1 | 6.1 |
| substeps for each frame at the end | 1160 | 437 | 525 | 198 | 212 | 274 |
| minutes | 89 | 51 | 54 | 38 | 38 | 42 |

The errors are means of four objects without the bear; one E of 0.2 MPa gives 4.0 and 7.5 mm. Every run was made once.

**Wrong photos:** until then every training on Deform360 saw photos from 2 to 5 s before the points they were to go
with. Preparing a clip cuts points and masks to the part that moves and copies the videos whole, and the start of that
part was not added when reading them (now `RecordedSegment` in `data/deform360.py`). Rendering loss at the end fell
from 0.027 to 0.012 with the right photos; the trajectory loss did not change, since five objects can be learned by
heart from any photo. The runs with given materials use no photos.

The size weight hardly matters between 0.002 and 0.01; without it the 001-rope came out worse. The trajectory loss
stays far from the target of 0.01. None of this was tried on objects that were not trained on.

## 9. The grid of the first frame

`total_lagrangian`, now the default (`reference_mpm.py`): particles keep the grid nodes of the first frame, however far
they move. What is pulled apart no longer tears, and what meets later no longer becomes one piece; in return parts that
meet have to push each other (`self_contact`), and nothing can tear. Off, the solver of the sections above.

Changed with it, 2026-12-30:

- **Every object in a batch has its own time step.** Until then the stiffest one set the step of all. How often particles
  and grid exchange their motion also damps it, so that a necktie moved up to 20 mm differently next to a stiffer object,
  and the gradient of E of a cloth changed its sign. Every training and every choice of materials with batches before this
  was affected. Now 21 clips move the same alone and in batches, to 0.04 mm in the mean.
- **The first frame no longer carries its weight** (`start_in_equilibrium`). For thin objects the balance has no definite
  answer: for 10 of 21 clips it was cut short, and the same clip moved differently in every run.
- **The Deform360 pads come from the markers on the fingers.** The released poses are off by about 1 cm, some by 15 cm.
- **What a pad feels is completed between the fingers** where they hide it (`touch_from`), a label like `hidden_hand`.

Mean error of the second half of each clip, in mm, with the materials chosen by the first half:

| | moving grid | grid of the first frame |
|---|---|---|
| 21 Deform360 clips | 19.6 | 20.1 |
| 6 EMPM clips | 25.7 | 24.4 |
| 94 random Deform360 clips, one material, median | 21.5 | 20.4 |
| of those, blown up | 5 | 1 |

`handoff/deform360_experiments/README.md` tells how each number was made, and what was tried without success.

## Does not generalize yet

- Fingers that no camera sees are **marked by hand** in five of the six EMPM clips (`hidden_hand` in
  `configs/joint_training/hydra/scene/empm.yaml`). A new recording would need new marks.
- E, friction and `kept_bend` are chosen per clip (`materials/measured_total_lagrangian.yaml`). Only E is to be predicted by PhysGM.
