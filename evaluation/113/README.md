# WL113 (Denoise_Reconstructor) reviewer artifacts

- **Worklog:** [docs/worklogs/113_WORKLOG_UPSTREAM_ECRO_SYNC_AND_PRIOR_RELATIVE_WITNESS.md](../../docs/worklogs/113_WORKLOG_UPSTREAM_ECRO_SYNC_AND_PRIOR_RELATIVE_WITNESS.md)
- **Protocol:** `experiments/ecro_rep113/protocol/rep113.json`. It records Stage B, Stage B Amendment 1 and Stage C, each frozen before its own evidence.
- **Cite as** "WL113 (Denoise_Reconstructor)". It is unrelated to `ecro_lr3_adapter`'s WL113.

## Verdicts (reported separately)

| question | outcome |
|---|---|
| Upstream integration | **SYNCHRONIZED AND QUALIFIED** (Stage B, under Amendment 1). WL115 learned ECRO-CAR (CAR1, plus CAR2 as replicate) was imported from `ecro_lr3_adapter` `57251d1a` and reproduces on LabServer69. |
| Prior-relative reconstruction | **NOT_SUPPORTED at the mandatory pre-training gate.** Stage C returned `STOP_NO_ACTIONABLE_HEADROOM`, so no learned arm was trained and learned-operator behaviour is unmeasured. |

## What is in this folder

**Synchronization**
- `upstream_manifest113.json`:
  - the imported files with their git blob hashes;
  - the authenticated checkpoints: sha256 recorded on the Main host and equal on the LabServer69 copies;
  - the excluded candidates and why they were excluded;
  - rollback and reproduction commands.

**Stage B** (`stageB/*.json`): native-contract reproduction on LabServer69.

| file | content | result |
|---|---|---|
| `ident` | checkpoint and code hashes | pass |
| `smoke` | small executability frame | pass |
| `tables` | 5 stored WL115 states | max rel diff ≤ 8.9e-7; support identical |
| `streams` | 5 stored WL115 4096-spp streams | rel RMSE ≈ 3e-8 |
| `edit` | geometry revisit; light superposition | bitwise; trivially exact |
| `prefix` / `prefix_r2` / `cycle` | the original bitwise rule | **FAIL, kept**; cause is GPU atomic accumulation order |
| `prefix_r3` / `cycle_a1` | Amendment 1 rule, with a native self-repeat control and a bitwise deterministic prior | pass |
| `semantics` | descriptive prior fidelity | — |

The light superposition is trivially exact because F0 has one light.

**Stage C** (development views only, fixed normalized operators)
- `witness113.json`: every view, spp, operator, arm and region.
- `verdict_C113.json`: the frozen rule outcome.
- `tables.md`: medians, per-view results, regions and residual structure.
- `witness_views.png`: the decision figure. ECRO / DIRECT relative MSE per development view at 4 spp, for both operators.
- `witness_spp.png`: median ratios against spp for ECRO, GENERIC, PERFECT (diagnostic), CORRUPT and the historical WL100 prior.
- `witness_regions.png`: region medians.
- `maps_F3_W1.png` and `maps_F1_W0.png` each show:
  - the GI reference;
  - the ECRO prior and the corrupted prior;
  - the signed residual;
  - the deterministic fixed-K bias terms |K(L) − L| and |K(L − P) − (L − P)|;
  - the direct reference and its coarse prior Bq.

**Provenance**
- `evidence_sha256.json` holds the sha256 of every Stage B and Stage C output on LabServer69 (`~/rest_rep113/repo/results/ecro_rep113/`).
- `manifest113.json` holds the hashes of this folder.

## Component ownership used in Stage C

```
camera ──► vertex 1 (x1) ──► vertex 2 (x2) ──► … (learned)
            e1 = direct at x1        e2 = direct at x2        hl = thr · T(x2, ω→x1)  [CAR table, camera events 3–24]
            (+ SSS walk NEE)         (+ ballistic through the sphere)
native:     LOW = e1 + e2                                       HIGH = hl
regrouped:  X_dir = e1               X_gi = e2 + hl                     (same regrouping in every arm; exact sum)
priors:     P_dir = Bq(x1, ω_cam)    P_gi = T(x1, ω_cam)
            coarse, once-scattered   CAR table read at the primary vertex: outgoing radiance with ≥ 2 events
```

## How to read the result

- **The information is right.** The ECRO GI prior is accurate: rel L1 3–6 % against e2 + hl, against 7.6–12 % for the historical WL100 prior on its own target. Its patch correspondence matters: the corrupted prior is 3.6× worse.
- **CT-AK-compatible edge-aware operator (K_geo, 17 × 17, geometry-only edge stopping).**
  - `P + K(X − P)` is 11 % worse than `K(X)` at 4 spp, and better in only 2 of 11 views.
  - The GI bias² nearly doubles, because the residual L − P carries the prior's piecewise patch / cell structure and its SSS-interior error. Its high-frequency fraction is 0.048, against 0.001 for L.
  - The largest remaining bias is in the direct group (e1), where the coarse Bq prior is 2.8× worse.
- **Isotropic operator.** Every prior helps (ECRO 0.71, GENERIC 0.70). The gain therefore comes from prior-relative filtering in general, not from ECRO-specific information.
- **Regions.**
  - With K_geo, contact neighbourhoods improve (0.43; few pixels) and the SSS interior degrades (2.98).
  - Negative output did not occur.
- **The PERFECT arm is not interpretable as a headroom bound.** Its output contains the reference's own noise, which breaks the reference-variance correction of the metric.
- **Reference precision.**
  - Reference SE / RMSE of DIRECT at 4 spp is 0.05–0.14 (median 0.11; target 0.10).
  - The reference variance is about 1.2 % of the MSE and is subtracted.
  - The decision ratios lie far from their thresholds, so the verdict does not depend on it.
