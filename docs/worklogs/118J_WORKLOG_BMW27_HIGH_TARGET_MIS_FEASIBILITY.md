# Worklog — BMW27 HIGH Target Estimation: MIS Feasibility PoC (2026-12-10)

Owner brief: "BMW27 HIGH Target Estimation의 MIS feasibility를 검증하라". This is a suffix batch in the BMW27 HIGH lineage (WL118E–118I). It is an independent proof of concept. Production code, representation, generator, loss, checkpoints and historical baselines are unchanged. There was no scene re-render, no training, no regression, and no clamping or outlier removal. No integration is authorised.

## Question

The production probe target estimator (pt114a / fast118b, probe mode) uses NEE only. It produced one extreme sample in flat BMW27 slot 1067650 (patch 16682, bin 2), replica 1, seed 1668000001:

- Lane 332 has value 153,092, which is 99.993 % of that replica's energy.
- The light arrives at probe event 2 through a grazing Beckmann rough-plastic lobe (alpha 0.01) on the car shell.
- These facts come from `~/bmw_peak_path_audit_v3.py` and `~/bmw_peak_path_v3_flat_20261210_012111.json` on LabServer69.

The question: does NEE combined with the BSDF-sampled light hit under MIS weights keep the same expectation and remove the heavy tail?

## Estimator contract

Code: `experiments/ecro_mis118j/mis118j.py`.

**Shared rules.**
- Event ownership and the integral are the production ones.
- Probe event 1 owns nothing. Event k ≥ 2 owns the direct light at vertex k.
- The light term is restricted to the domain production NEE can reach: non-delta lobes, `wo.z > 1e-6` in the flipped shading frame, and the visible front of the single area light.
- So in the MIS arms, the BSDF-hit term is counted only for non-delta samples with `wo.z > 1e-6`. It is owned by the vertex that drew it. At k = kmax = 95 the arm draws one extra BSDF sample so that event 95 keeps both strategies.
- Light paths through delta or transmission lobes stay excluded in every arm, exactly as in production.

**Arms.**

| Arm | What it counts |
|---|---|
| `nee` | Production estimator. Same PCG32 stream as fast118b. |
| `bal` | Same NEE sample × balance-heuristic weight, plus the BSDF-hit term × complementary weight. |
| `pow` | As `bal`, with the power heuristic (β = 2). |
| `bsdf` | BSDF-hit term only, weight 1. An independent unbiased strategy, used only to check the expectation. |

**Slots.** One problem slot and five controls:
- the problem slot 1067650;
- two other bins of the same patch: 1067648 (bin 0) and 1067688 (bin 40);
- three accepted slots elsewhere, chosen with a fixed random draw from the archived counts ≥ 400: 48314, 624230 and 681907.

**Statistics** (`ana118j.py`, rules written before the main run):
- Scalar per sample = R+G+B.
- Run-mean SE from 64 batch means.
- Pair test: |z| ≤ 3 is CONSISTENT. A pair is UNRESOLVED when either arm's whole-run maximum single-sample share exceeds 1 %.
- Equal-sample comparison: per-sample variance. Equal-time comparison: variance × seconds per sample, given both for wall time and for GPU kernel time (eval + sync of the traced loop, compile excluded).

## Validation (exact)

- **V1.** The `nee` arm replays historical replica 1 of the problem slot. Results:
  - accepted count 423;
  - mean rel L1 vs the archived table 1.3e-8;
  - lane 332 = 153,092.17, identical to the audit.
- On the identical lanes, MIS gives:
  - `bal`: replica mean 0.44 (instead of 362), lane 332 = 5.90, maximum share 3.4 %;
  - `pow`: replica mean 0.44, maximum share 2.0 %.
- **V2.** The `nee` arm vs production `fast118b.trace_deep_sym` on new seeds over the six slots: identical accepted masks, per-lane difference 0.0.

## Results

**Runs on LabServer69 (RTX 3090).**
- Main run: 2^26 proposals per slot per arm, launches of 2^20 per slot.
- Independent NEE run `neeH`: 2^28 per slot.
- Post hoc extension: added after an inconsistent pair appeared, and labelled as such. It adds `neeH` +2^28 and `bal` +2^28 per slot on new streams, pooled with the main run.
- Final sample counts: `neeH` 5.4e8 per slot; `bal` 3.4e8 per slot. These are proposals; accepted samples are fewer.

**Expectation, pooled (mean ± 1 SE, R+G+B).**

| slot | MIS bal | BSDF-only | NEE (neeH) | bal vs neeH | bal vs bsdf |
|---|---|---|---|---|---|
| 1067650 (peak) | 1.06873 ± 0.00015 | 1.06882 ± 0.00028 | 1.065 ± 0.029 | z 0.12 CONSISTENT | z −0.27 CONSISTENT |
| 1067648 | 0.027369 ± 8.5e-6 | 0.027416 ± 4.9e-5 | 0.02714 ± 1.9e-4 | z 1.19 CONSISTENT | z −0.94 |
| 1067688 | 0.024864 ± 5.5e-6 | 0.024863 ± 2.3e-5 | 0.02469 ± 4.0e-4 | z 0.45 CONSISTENT | z 0.01 |
| 48314 | 9.315e-5 ± 3.0e-7 | 9.463e-5 ± 7.1e-7 | 8.98e-5 ± 6.4e-6 | UNRESOLVED (NEE max share 6 %) | z −1.91 |
| 624230 | 2.37825e-4 ± 1.1e-7 | 2.3759e-4 ± 4.2e-7 | 2.3766e-4 ± 1.0e-6 | z 0.16 CONSISTENT | z 0.53 |
| 681907 | 0.0213268 ± 3.3e-6 | 0.0213247 ± 1.5e-5 | 0.021298 ± 1.5e-5 | z 1.82 CONSISTENT | z 0.14 |

`pow` agrees with `bal` and `bsdf` on every slot. Its largest deviation is z −2.77 vs `bsdf` on 48314.

**Inconsistencies seen before pooling.** Both are explained by NEE's tail, not by MIS:
- The 2^26 `nee` run is INCONSISTENT on 1067648 (−3.0 %, z 22.9).
- Before the extension, `bal` vs `neeH` on 624230 gave z 3.5.
- In both cases the larger independent NEE run moves onto the MIS value. The batch-means SE of NEE underestimates its error when the rare large samples are missed. The 1 % maximum-share rule does not detect a missed tail, and the frozen labels stand as stated.

On the problem slot the true mean is ≈ 1.069. Historical replica 1 gave 362 (one hit), and the 2^26 NEE run gave 1.29 ± 0.11.

**Heavy tail (problem slot, 512-proposal replicas, MIS from the pooled `bal` run).**

| | NEE | MIS bal |
|---|---|---|
| Per-sample variance | 3.7e5 (neeH) – 6.6e5 (main) | 6.0 |
| Replica max single-sample share: median / p99 / max | 0.10 / 0.34 / 1.00 | 0.023 / 0.031 / 0.056 |
| Replicas with one sample > 50 % | 0.68 % | 0 |
| Max replica estimate / mean | 3.7e3 – 5.7e3 | 1.6 |

**Variance ratio NEE / MIS bal.** The two NEE runs give different NEE variance estimates under the heavy tail, so each ratio is a range:

| slot | equal samples | equal GPU kernel time |
|---|---|---|
| peak | 6.2e4 – 1.1e5 | 5.8e4 – 1.0e5 |
| controls | 3 – 8.4e3 | about 6 % below the equal-sample ratio |

Control ranges by slot: 1067648 3–831, 1067688 3.5e3–8.4e3, 48314 135–724, 624230 29–135, 681907 34–62.

**Cost** (median per proposal, main run):

| Arm | Kernel time | Wall time |
|---|---|---|
| `nee` | 0.0691 µs | 0.218 µs |
| `bal` | 0.0728 µs (+5.4 %) | 0.221 µs (+1.7 %) |
| `pow` | 0.0729 µs | 0.222 µs |

Wall time is dominated by per-launch tracing and host bookkeeping. GPU utilisation was low in this PoC because of the launch structure; this is not a property of the estimator.

## Conclusion

- **Variance.** The MIS target estimator substantially reduces the observed extreme variance. On the problem slot the reduction is 4–5 orders of magnitude at equal samples and at equal time. On every control the variance is no higher, and up to three orders lower.
- **Expectation.** MIS agrees with an independent BSDF-only estimator on all six slots, at 0.01–2 % precision.
- **Production NEE.** MIS agrees with the production NEE estimator on five slots, within NEE's attainable precision (about 2.7 % at the peak with 5.4e8 samples). On 48314 the NEE comparison is UNRESOLVED.
- **Scope.** The contract-preserving MIS form keeps the delta and transmission exclusions and per-event ownership. It is feasible in this PoC scope: six slots, one scene, Mitsuba 3.8.0.
- **Not measured.** Effects on the full HIGH table, on cameras, on training, and on other scenes. No integration was done.

## Reproduction

The scripts are in `experiments/ecro_mis118j/`. Deploy them to `~/rest_mis118j/` on LabServer69. They read `~/rest_high118e/repo`, `~/rest_stab118c/bmw/scene_v2/scene_bmw118b.xml`, `~/rest_high118e/stageC/bmw/table_1.npz` and `~/bmw_peak_path_audit_v3.py`.

```
bash ~/rest_mis118j/restart118j.sh probe 65536 2        # V1 / V2 validation + timing probe   (~4 min)
bash ~/rest_mis118j/restart118j.sh main 1048576 64      # four arms 2^26 / slot + neeH 2^28 (~19 min)
bash ~/rest_mis118j/restart118j.sh ext 1048576 256      # post hoc extension neeH +2^28, bal +2^28 (~17 min)
cd ~/rest_mis118j/results/main && $PY ../../ana118j.py . && $PY ../../ana118j.py . ../ext
```

`$PY` is `~/NeuralShaderDemo/external/8dna26/.venv/bin/python`; the chain sets the env117 variables.

**Outputs.**
- `evaluation/118J/` holds `validate.json`, `analysis.json` and `analysis_pooled.json`.
- Raw per-replica arrays are on LabServer69 in `~/rest_mis118j/results/` and locally in `results/ecro_mis118j/` (gitignored).
- Two aborted main starts remain as `main_aborted_*`. They were relaunched for launch size and kernel-time recording and are not used.
