# Which object a point belongs to, learned together with its material (2D)

Small scenes that ask whether an MPM can correct a wrong segmentation from motion, before anything of it goes into the 3D code.
The true motion comes from finite elements (`scenes.py`), not from the MPM that learns.

| File | What it does |
|---|---|
| `scenes.py` | blocks laid and glued on a table, a soft cloth, a block on a box, and how they really move |
| `fields.py` | 2D MPM with a velocity field for every object, contact, friction and a bond of limited strength between objects |
| `segment_fields.py` | learns the object of every point, E, hold and bonds; up to 20 objects by default |
| `score_fields.py` | errors on motions that were not learned, borders found, bonds, and a picture |
| `check_fields.py`, `check_objects.py` | the solver against the finite elements, its gradients against differences, 5 against 20 objects |
| `learn.py`, `score.py` | the first version, without objects: every point learns how much pull it bears |

PyTorch with CUDA and matplotlib are enough:

```bash
python segment_fields.py run.pt 100 motion 0 20 "truth;wrong;wrong, free"
python score_fields.py run.png run.pt
```

`truth` starts from the right objects and is an upper bound. The cue `motion` uses the true places with 1 mm of noise, also
when the loss is an image. Density, nu and friction are given. E is not recovered well: what is glued comes out too soft.
