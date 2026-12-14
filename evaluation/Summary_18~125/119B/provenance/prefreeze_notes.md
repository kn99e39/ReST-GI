# WL119B pre-freeze notes for the worklog (Implementation Fact / Reproducibility)

## Full-budget timing probe (probe_b1, 2026-12-05 14:15-14:53, repo_dev code before fix round 2) — ran at PRIMARY seeds and budgets
Units and what was inspected (disclose: the primary run reproduces these units up to GPU nondeterminism):
- Stage A: ref LZ_VTL path p0 26 s; ref S105_V0 path p0 23 s; ptracer LZ_V0 p0 63 s; dec S105_V0 s0 119 s; dec LZ_VCL s0 / s1 56 s;
  deploy S_V0 16 spp x 16 reps 19 s; photons LZ s0..s3 ~3 s each (67M photons); lens_analytic LZ 24 s (CPU).
  INSPECTED: Stage B camera check LZ at the frozen budget: ok, 1 exceeding block of 875 (allowed 14), pooled rel diff 0.0006 +- 0.0010,
  z quantiles 50/90/99 = -0.06 / 1.16 / 2.09 (dev SCALE 16 had 20 > 14: dev artifact).
- Stage C: srcan sph L1 312 s (nvidia-smi peak 20.3 GB, torch 16.3 GB); srcan lens L1 321 s (23.8 GB / 19.3 GB); f2 9 s; ridge sph 6 s,
  lens 30 s; collide sph 99 s, lens 383 s (CPU, 7 workers, GPU idle); colverify one light 5 s.
  INSPECTED: C.1 qualification (sph coarse): bin pooled 0.0 [0, 0.0064], q90 0.022 (<= 0.05: passes directly; null 0.029), flux 1.00006.
  SEEN in a comparison printout (re-probe): S2 selection sph = spr_m16 (cell-uniform and deployable), lens = none; eps16_spread sph 0.1218,
  lens 0.0539; C6 nonlocal exit share medians sph 0.833, lens 0.881; valid_frac sph 0.918, lens 0.971.
- Stage D: table LZ coarse r0 15 s; probe S_V0 s0 / s1 98 s each (single process ~20 % GPU); gtablecfg l128 L4 m4 r0 / r1 55 s each;
  dval l128 ZC L4 m4 s0 38 s.
  INSPECTED (S_V0, both seeds, launch jackknife, 16 launches per seed): candidate errors per ROI were printed (e.g. receiver_minus_caustic
  SA_coarse_m1 0.102, SA_spr_m1 0.036, SA_spr_m4 0.022; floor_far SA_coarse_m1 0.067), n_eff (receiver_minus_caustic 12.7,
  receiver 6.1, ceiling 14.7, floor_far 53.5, walls 318), table semantics ok (coarse -6.4e-5 +- 2.9e-5, spr 1.7e-5 +- 2.7e-5, bound 1e-4),
  v_pt contract ok.
- Stage E: fit S full s1 20k 143 s (0.9 GB, ~85 % GPU single); fit S orc1a s1 20k 146 s; ecam S_full_s1_k20 l128 ZC s0 34 s (~30 % GPU);
  f2o coarse r0 10 s; r2o coarse r0 2 s. NOT INSPECTED: fit errors, ecam values.

## Pilots at NON-primary seeds
- probe_b3 (Stage D evaluability; camera k = 2, 3; LZ coarse table replicas 2, 3): S_VCS:floor_caustic 58 full blocks, n_eff 17.6
  (launch jackknife); S_VCC:ceiling n_eff 309; contract ok everywhere (S_VCS caustic energy 0.9996 +- 0.0009); table semantics ok
  (S_VCS coarse 6.8e-6, spr 8.0e-7; S_VCC coarse 5.2e-4 vs bound 9.8e-4). 6 concurrent probes ~85 % GPU; 615 s for 6 jobs (S_VCS tail).
- probe_b6 (fit concurrency, fit seeds 7 / 8 / 9): wall times only.

## Memory re-probes (srcan lens L1, primary seeds; only max relative differences printed)
- probe_b2 (batches 32 -> 16, Dr.Jit malloc cache flushed per chunk, torch expandable segments): numerically identical outputs;
  lens 23.6 GB (torch 18.2), sph 17.1 GB (torch 15.2).
- probe_b4 (float32 stream accumulators): lens 22.2 GB (torch 17.1); q99 relative difference 1.1e-7.
- GPU nondeterminism (also between two float64 runs b1 / b2): ~5000 of ~9.4M dictionary F1 entries flip zero / nonzero (single chain
  samples), total-flux relative difference <= 1.3e-5. Stage C outputs are not bit-reproducible run to run.

## Design changes made after seeing probe / pilot / dev outputs (pre-freeze, disclosed)
- Stage D support gate: n_eff >= 20 applies to block-bootstrap SEs only (S_V0:receiver_minus_caustic n_eff 12.7 at primary seeds,
  S_VCS:floor_caustic 17.6 in the pilot would otherwise make H_OUT structurally undecidable).
- srcan GPU memory (execution only), per-stage process counts, Cpost overlapped with Stage D, Stage D held-out replication (Dho),
  fix round 2 (review of devchain2: fixspec2_b.md).
