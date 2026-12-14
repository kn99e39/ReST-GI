# WL132 implementation interface contract (shared by all ecro_int132 modules)

This file is the authority for the module boundaries during implementation. The design is in
`docs/plans/UNIFIED_ECRO_FRAMEWORK_WL132.md`. The torch core is `core132.py`, tested by `tests132.py`. Do not edit core132 /
tests132 in a work package; report the changes you need. Historical packages are read-only: import or copy, never edit.

## Stacks (local RTX 5080, single machine)
- **new**: `C:\Users\dna10\rest_rt117_venv\Scripts\python.exe`. It has
  Python 3.11, torch 2.8 + triton-windows, and Mitsuba 3.9.1 / Dr.Jit 1.5 from `external/mi39_dyn101` via `env117`
  (`RT117_MI_DIR` = `DYN101_MI_DIR` = `C:\Projects\ReST-GI\external\mi39_dyn101`). Used for LR3 and XRI.
- **legacy**: `C:\Projects\ReST-GI\external\8dna26\.venv-cu128\Scripts\python.exe`: Mitsuba 3.5.1 / Dr.Jit 0.4.6, torch 2.8.
  Used for D01, `tracer_d01` (set `D01_LOOP_RECORD=0` on the 5080), WL128 / WL130 / WL130A optics and the WL126D historical H2.
- **wsl**: BMW27 only, later.
- Always set `PYTHONDONTWRITEBYTECODE=1`. Set TF32 off.
- GPU budget for development smokes: ≤ 4 GB per process while other work packages run. Long jobs are not started by work
  packages.

## Scene backend API (one class per scene: `LR3Backend` in lr3_132.py, `D01Backend` in d01_132.py)
```
be = Backend(config)                      # loads scene, carrier
be.N                                      # opaque patches (carrier of the learned transport; optical domains are NOT patches)
be.geostate(dev)                          # model86-compatible GeoState (cen, nrm, tan, area, mat, hit [N,K], dbin [N,K]); D01 also rw_ray [N,K]
be.mat_rows()                             # generator material rows (model.native.mat_states replacement) or None for scene86 default
be.chart(basis)                           # core132.Chart with EXACT node masses (LR3: core132.exact_chart_masses over the mesh pieces;
                                          #   D01: analytic rectangle tents) and the active-node rule (M_MIN = 0.02 on raw masses)
be.relation(basis, dev, kind='native')    # core132.Relation incl. hr / hs / ga (functional) and domain flags; kind 'dense' optional
be.source(lights, basis)                  # (s [N,64,3], sigma [N,S,64,3]) float32, sum_s m~_s sigma_s == s (to float rounding)
be.revision()                             # dict: geometry / source / domain / camera revision ids (content hashes)
```

## Pointwise single-flight sample sidecar (training targets; one file per item; same lights as the item)
`<item>_pt132.npz` holds:
- `sigma` [L,N,S,64,3] float16, the functional source of each light.
- `pid` [L,M] int32, `bn` [L,M] uint8.
- `u`, `v` [L,M] float16: chart coordinates of the probe point.
- `tz`, `tp` [L,M] float16: within-bin coordinates of the probe direction (core132.bin_local convention, patch frame).
- `val` [L,M,3] float32: the probe's probe-event-2 contribution, i.e. the per-sample f2 estimand before averaging.
- `ok` [L,M] bool.
- `meta` json: estimator, seed, samples per (patch,bin), stack, code sha256.

The probe point and direction come from the qualified `field_components` sampling. The value is that probe's f2 path contribution.
Contract check: the per-(patch,bin) mean of `val` over `ok` samples must agree with an independent `f2` table within its standard
error.

## Integrated frame record (camera; produced by both backends)
- `components`: dict of [H,W,3] float32 per tag. Required tags:
  - `EMIT`, `E1`, `E2`;
  - `HIGH_single` (functional / scalar single flight read at x2);
  - `HIGH_tail` (broadcast Q/P);
  - optical tags (D01): `OPT1_FIX_<fam>`, `OPT1_BOUNCE_<fam>`, `CAM_<tag>_<kind>`, each with an R0 event label.
- `events`: dict tag → R0 event class in {0, 1, 2, '>=3'} (or an exact count where known).
- `frame_xri`: (9,H,W) in [E1, E2, HIGH] order for the XRI adapter. HIGH = sum of the ≥ 3 event tags. LOW optical events go to E2's
  slot only through the declared mapping (plan §8.1). EMIT is excluded and added after reconstruction.
- `provenance`: list of core132.Prov JSON records for every state consumed.

## Ownership rule (plan §7.3)
Any path segment that meets an optical domain boundary is owned by optics:
- relation rays, camera continuations and probe paths terminate there;
- shadow rays are occluded by domains.

## Functional source and masses (wave 3 / wave 4 decisions, 2026-12-14)
- Native scalar source `s` is unchanged (bitwise to pt114a / tracer_d01).
- `sigma_s` is the hat-weighted area average of the incident field: sigma_hat_s = sum_i h~_s(x_i) E(x_i) / sum_i h~_s(x_i), estimated
  on its own 256 area-stratified low-discrepancy points per patch (independent of the native source points). It is then rescaled
  per (patch, bin, channel) so that sum_s m~_s sigma_s = s exactly (core132.sigma_rescale).
  - If the rescaled sum is 0 while s > 0, sigma falls back to broadcast (counted).
  - If s == 0, sigma = 0 (the sigma_hat share zeroed there is reported).
  - Consequence: sigma inherits the error of the native s (by design). The functional and the scalar arm see the identical scalar
    source, so a C3-vs-C3s difference is attributable to the functional degrees of freedom.
- Multi-light configurations: sigma is DEFINED as the sum of the per-light sigma (each rescaled to its own per-light s).
  Stage D evaluation frames use one light per frame.

## Process discipline
- Historical-vs-integrated bitwise evidence (Stage B, XRI groups A/B) comes from SEPARATE processes with saved, hashed outputs.
  Opening the historical rtlr3_r117 renderer and LR3Backend in one process makes E1/E2 depend on call history (rel L1 up to 4.7e-5,
  cause not isolated); in-process comparisons are non-evidence.
- Every selftest writes a top-level pass flag and exits nonzero on failure, so a chain can gate on it.
