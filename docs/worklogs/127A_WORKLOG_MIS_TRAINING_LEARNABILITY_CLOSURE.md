# Worklog — WL127A MIS training learnability qualification closure (2026-12-12 – )

`ecro_lr3_adapter` · vislab70 (RTX 3090, host GPU 0; RTX 3080 Ti, host GPU 1, by the sharing rule) in the `run70a.sh` container · suffix continuation of WL127

## Question

With an independently qualified evaluation predictor and the original 64-proposal training budget, does Balance MIS enable the unchanged ECRO generator and VDEN OWN objective to learn BMW27 more stably and meaningfully than matched NEE supervision?

This is a suffix batch. It closes WL127's evidence gap and opens no new hypothesis or mechanism. Only the precision of the independent evaluation predictor changes. The training targets stay at 64 proposals per slot.

## Why WL127 was unresolved

WL127 stopped at its frozen qualification gate with TRAINING_INELIGIBLE (see [WL127](127_WORKLOG_MIS_CROSS_SCENE_LEARNABILITY.md)). That verdict is preserved; WL127A does not reinterpret it as a training failure.

- **What failed.** The BMW27 independent predictor (two 512-proposal Balance MIS halves) had a whole-table split-half relative L1 of 0.616 (panel 0) and 0.397 (panel 5), above the 0.35 cap. LR3 had 0.068 / 0.066.
- **What was not run.** No dataset, training run or rendering exists.
- **What is unresolved.** The BMW27 OWN diagnostics (γ* 0.059–0.079 in both arms) cannot be separated from predictor noise.

## Sessions and provenance

- **2026-12-12, this session.**
  - The owner placed the batch on vislab70 ("70번"). The brief named LabServer69.
  - The owner first asked for the RTX 3080 Ti (GPU 1). The unchanged BMW27 trainer peaks at 12.8 GB of allocated memory (WL127 development measurement), so it does not fit in 12 GB.
  - Asked about this, the owner chose the RTX 3090 (GPU 0) and asked that its usage times be agreed with the VisModeling session, which shares the server.
- **Copy and environment.** The vislab70 copy of WL127 and its environment were set up and verified earlier the same day (commit `373b7836`):
  - Host CentOS 7 (glibc 2.17) cannot load Dr.Jit 1.3.1. Jobs therefore run in a detached Ubuntu 22.04 container with only host GPU 0 and the same interpreter, Mitsuba / Dr.Jit install, code and data as LabServer69.
  - The LR3 evidence banks regenerate bitwise. The BMW27 banks agree to rel L1 ≤ 5e-6 (BMW27 is not bitwise across machines).
- **GPU coordination (agreed with the VisModeling session, 2026-12-12).**
  - Phase A (evaluation predictor and diagnostics) runs in the window before their Stage L training starts.
  - Phases B and C (datasets, training, render) need the 3090 almost exclusively (BMW27 trainer ~13–14 GB plus LR3 ~5 GB). They start only on an explicit release, after the owner sets the priority between the two batches.
  - These holds are scheduling only; no rule depends on them.
- **GPU sharing rule (owner, 2026-12-12, after the first agreement).**
  - Whichever project is on the 3090, the other uses the 3080 Ti where it can.
  - A project that needs the 3090 asks, and the other moves to the 3080 Ti where it can.
  - The VisModeling session acknowledged the rule. Their WL123 needs the 3090 no earlier than about 00:30 KST on 2026-12-13. They will announce Stage 0 and Stage L beforehand, and their 3080 Ti work is expected to stay at or below ~4 GB.
  - For WL127A:
    - Phase A fits on either GPU and can move between them by a stop and relaunch, because every stage skips existing atomic outputs.
    - The BMW27 trainer (phases B and C) does not fit in 12 GB.
    - The launcher became `run70a.sh GPU …`, and the host GPU of every launch is logged.

## Frozen design (summary of `experiments/ecro_mis127a/protocol127a.json`)

**Unchanged.** Every WL127 contract except the evaluation predictor budget:
- fixtures, estimators, decomposition;
- generator, recipe, seeds, item order;
- the 64-proposal training targets and their frozen seeds;
- dead stop, continuation gate, full plan and the render code.

The frozen `ecro_mis127` files are imported unchanged. Their SHA-256 hashes are checked against `FREEZE_6e0ad0be.sha256` before any stage runs.

**Evaluation predictor ladder.**
- **Halves.** A predictor half is the accepted-count-weighted pool of 512-proposal-per-slot Balance MIS whole-table chunks: f = Σ f_c n_c / Σ n_c per slot, where f_c is the stored conditional mean over accepted samples and n_c the accepted count.
- **Tiers.** 512 / 2,048 / 4,096 proposals per slot per half, which is 1 / 4 / 8 chunks. 4,096 is the frozen maximum.
- **Seeds.**
  - Chunk 0 of a pilot panel is the WL127 pilot half, read-only.
  - Chunk 0 of a validation panel is the frozen dataset127 validation bank.
  - Chunks 1–7 use the new block 1274000000 + 100000·lr3 + 1000·panel + 100·half + chunk.

  Halves are disjoint, and no predictor seed equals a training, pilot, physical, source, render or development seed.
- **Panels.**
  - BMW27: pilot panels 0, 5 and validation panels 12–15 all go to 4,096. The design is fixed, with no early stop, and every tier is reported.
  - LR3: pilot panels reuse the qualified WL127 halves. Validation panels 12–15 start at 512 and extend through the same ladder only if they are above the cap.
- **Rules (cap 0.35, whole split-half Σ|A − B| / Σ|B|).**
  - **PREDICTOR_QUALIFIED** needs both pilot panels at or below the cap at the final tier; otherwise the outcome is PRECISION_UNRESOLVED.
  - **VALIDATION_QUALIFIED** needs all four validation panels at or below the cap; otherwise the outcome is VALIDATION_PRECISION_UNRESOLVED. Panels 12–15 are the only independent validation directions; the probe and full validation items are brightness-scaled copies of them.
  - **Components.** Single Flight and Global are labelled per panel; a passed whole gate does not qualify them.
  - **Training eligibility** needs both conditions in both scenes.

**OWN diagnostics.**
- The unchanged `pilot127.gamma` is applied to the original WL127 64-proposal pilot replicas against the qualified pooled predictor, and against each half alone.
- Stratified loss accounting covers:
  - sampling-induced zero targets;
  - persistent high-energy slots (top 1 % in both halves);
  - low-energy slots;
  - slot dominance;
  - the target-versus-predictor denominator ratio.

  It is diagnostic only.

**Datasets.** `dataset127a` is `dataset127` except that validation items take half 0 / half 1 of the qualified predictor (f2 / fhF and f2b / fhFb) times the frozen scale.

**Training, gate, full plan.** The `experiment127.train`, `queue`, `gate` and `full_runs` functions are imported unchanged.

**Render.** `render127` is unchanged except that the native oracle tables use the scene's qualified tier: BMW27 4,096 per half, LR3 512. The physical camera reference stays at 2 × 512 spp. It is labelled qualified only where its own HIGH split-half L1 at 4 × 4 is ≤ 0.35.

**Phases.**
- **A:** authenticate, ladder, decision, OWN diagnostics.
- **B:** probe datasets, probe training, gate.
- **C:** full datasets, full training, render.

Each phase is one detached chain, started by an explicit release.
