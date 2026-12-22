# EMPM Warp MPM source

These files are copied from:

```text
empm/phys_sim/diff_simulator/warp_mpm/
```

Source commit: `8e241057ca9ec6ad19c3fb7d75dc7407baba8de0`.

Copied files: `warp_utils.py`, `mpm_data_structure.py`, `mpm_utils.py`,
`mpm_solver_diff.py`, and `interface.py`. Local changes add relative package
imports, end-of-frame sampling, per-frame trajectory-gradient seeding, and the
missing initial-position gradient return. Non-leaf Torch tensors retain their
gradient before Warp wrapping. The trail interface also returns per-frame
deformation gradients and seeds their rendering gradients into the Warp tape.
Because the released Warp initial-position adjoint becomes non-finite around
contact, geometry position uses an explicit straight-through gradient; E, nu,
velocity, and deformation-gradient paths retain Warp adjoints.
Non-finite or extreme Warp adjoints at discontinuous contact boundaries are
sanitized and clipped at the custom-autograd boundary before entering PyTorch.
The EMPM submodule remains unchanged.
