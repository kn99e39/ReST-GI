# WL125A — Resolution-preserving Functional Transport Compression

## Scope freeze · 2026-12-10 KST

WL125 reduced the angular state to sixteen domains. WL125A retains the original 64-bin state. The owner directed the experiment to run on the existing `ecro_lr3_adapter` checkout. New paths isolate all code, runs, and reviewer evidence. The local RTX 5080 executes all CUDA stages.

```text
Native s[64,RGB]  →  cᵀs → a(cᵀs) ──────────────────┐
             └─────────→ 16×16 stored functions → Bq[64,RGB]
                                                     ↓
Native s[64,RGB] → cᵀs → Q/area/P → y_global    C_G → E1[64,RGB]
                                                      ↓ cᵀ
                                      y_global + y_single → native CAR → HIGH
                                                     native physical LOW + HIGH
```

For each patch and RGB channel, positive coefficients describe a function evaluated at the original four outgoing and four incident addresses of a block. Order the original 4×16 cosine-ring and azimuth lattice into adjacent 2×2 groups. The fixed permutation maps each address exactly once. Each local address is assigned a distinct coordinate in (0, 1/4, 3/4, 1) using the cosine-ring-major order. B4 uses three quadratic Bernstein functions of the mean of the two coordinates and a localized term. B7 uses a quadratic outgoing × linear incident Bernstein basis and a localized term. The same selector is stored across RGB. Its bank contains three reflection caps, two coincidence caps, two local offset bands and each of the sixteen isolated entries. Curved caps are derived from the original representative unit directions. The smooth ablation replaces the bank term with a smooth bump of the same coefficient count. A block has a single positive localized contribution, which limits multiple discontinuities and simultaneous peaks.

Coefficients store FP32 values. B4 requires 12,544 bytes per patch and B7 21,760, including their 256 single-byte selectors; the packed bank is 11,776 shared bytes. The original isolated rank-16 payload is 24,576 bytes. With original receiver/global c retained, B4 requires 24,832 bytes and B7 34,048 before shared overhead. ER also retains a for the native final decoder. The CUDA kernel assigns one thread per patch, native outgoing address and channel, performs sixteen positive block-vector contractions and writes directly to the original output address. Every one of the 64 incident values is read independently. Work scales quadratically in direction count for fixed four-entry groups, whereas native application scales with direction count times rank.

The explicit entry lookup, synthetic checks, matched controls, sampling streams, and decision bounds are defined in the committed `protocol125a.json`. Source encoding, native geometry rays, coupling weights, (c^TE_1), global (u/Q/P), the CAR decoder, and physical LOW retain their original implementation contracts. The geometry generator reads frozen ECRO geometry/material tokens and block direction relationships. Coefficients use softplus, and each block uses an argmax selector with a straight-through softmax during training. Historical CAR and ER checkpoints are frozen. Matched rank16 is a geometry-conditioned adjustment of both positive sender factors, with the historical c still used by the receiver and global branch.

Initial synthetic engineering checks in `results/fc125a/dev` compared all 4096 entry addresses, independent one-hot actions, source sums and exact zero on CUDA. These are development checks before reading primary outcomes.

## Execution and diagnostic evidence

The operator definition, datasets, and criteria were frozen at `c6899e1f`. The camera, capacity, and lifecycle drivers were frozen at `8202dcb9`. The first timing attempt stopped before writing a result because the reused WL124 accounting helper also expects a knot count. The corrected wrapper provides the native CAR readout's knot count and reruns all timing trials. This affects accounting only. No weights, reference images, thresholds or native matrix fits were altered.

Reproduce from the LR3 checkout with the local Python 3.11 / PyTorch 2.8.0+cu128 environment.

```powershell
& C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_fc125a/run125a.py results/fc125a/primary
& C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_fc125a/review125a.py results/fc125a/primary evaluation/125A
```

The input manifest hashes both CAR-16 checkpoints, both WL86 checkpoints and the forty paired archive cases. The tested operator is source-linear, and the actual native replay compares the same original gather addresses and quadrature weights. Fitting precision uses three independent 256-draw planar ER matrices. SSS actions are paired first-event estimates on native relation rays. The SSS comparison uses sixteen reserved lights per fixture with twelve fitted and four held. Patch/bin means are defined only on the observed rays. A fit to these actions does not identify every entry of a physical SSS matrix. The ER training target is local tangent-space scattering and lacks pointwise spatial and curvature variation within the receiving patch.

### Matrix compression and physical capacity

- Native matrix fits covered eight scene/checkpoint combinations with stratified material patches, two actual-light sources, one-hot, narrow and distributed probes. The explicit dense/native operation is an independent numerical control. On CAR, B4/B7 one-hot action errors averaged 13.56%/10.67%, compared with 1.49%/1.16% for rank8/rank14. On WL86 they averaged 11.77%/10.32% versus 2.75%/1.45%. The 3% compression criterion fails for both functional settings.
- For the two strongly directional planar ER materials (IDs 1 and 2), physical B7 one-hot median relative L1 is 38.84% and 27.27% versus 84.60% and 66.48% for rank14 and 75.99% and 49.44% for smooth7. Independent half-vs-mean errors are 5.19% and 2.10%. The localized term helps on the qualified sharply directional probes. For material 0 the rank14 error is lower than B7, 10.84% versus 11.87%. Opaque diffuse materials 3–5 show negligible absolute functional error at this numerical precision.
- For the SSS patch-action fit, the best B4/B7 held sphere errors are 24.03% on N5 and 27.15% on N7, versus 28.57% and 31.02% for the trained rank16 control. The rank16 arm is stronger on the opaque subset (5.13% and 5.27% versus 6.11% and 6.07% for B7). The independent two-stream sphere discrepancy is about 5.4%. The SSS action control does not isolate a consistently large benefit from the localized term. Its coefficients fit the direct physical actions, with geometry-dependent selectors fixed from the initial native fit.
- On held training scenes and lights the fitted geometry heads reached 9.27%/9.27% for B4 versus 9.52%/9.44% for rank16 in SSS. On the ER tangent-space supervision the best B7 held values were 10.20%/10.15% versus 10.10%/10.69% for rank16 and 14.38%/14.05% for smooth7. These are sampled supervision metrics; the independently rendered end-to-end comparisons decide transport utility.

### Reproduction details

Let p and q denote the output and input local coordinates. With x = (p + q)/2, the B4 bases in storage order are (1−x)², 2x(1−x), x², and the chosen indicator H. B7 bases are the products of [(1−p)², 2p(1−p), p²] with [1−q, q] in that nesting order, followed by H. Each stored coefficient multiplies one basis term and the operator adds them. Smooth7 takes H = 16p(1−p)q(1−q). The cap bank uses the dot product of the native bin directions against the incoming direction or its tangent-plane reflection. A cap is set when that dot product exceeds the cosine of its threshold angle. The selector chooses a whole 16-bit mask for each angular block and patch. It is shared across RGB.

C0 replays the original checkpoint. C1 builds the full original matrix offline. C2 fits independent nonnegative rank8/rank14 controls under the B4/B7 payloads. C3 uses original positive sender factors multiplied by the exponential of a trainable bounded geometry-only correction. Its generated sender factor c is distinct from the inherited c used by the receiver and global operator. C4 has the same seven positive block coefficients and a smooth seventh term. Reference after source encoding, factorized approximation, localized capacity, fitting, and receiver compatibility are distinct measurement axes.

### Measured RTX 5080 lifecycle

Five warmed, synchronized trials per arm and checkpoint used the native sequence edit from frames 0→2 and the native CAR camera at 256² and 64 spp. Source-only update changes RGB light power. The candidate reuses its learned weights and regenerates the scene-specific coefficients on geometry edits. Each runtime JSON records isolated native/candidate generation, sender application, dense expansion, next-event coupling, receiver, HIGH lookup, and all lifecycle stages. Separate job submissions prevent concurrent benchmark arms.

| Arm | Sender matvec median across the two runs | Light update-to-frame | Geometry edit-to-frame | Counted resident transport bytes |
|---|---:|---:|---:|---:|
| Historical CAR | 0.240–0.249 ms | 84.7–84.9 ms | 1.731–1.747 s | 353,116,640 |
| Matched rank16 | 0.241–0.247 ms | 85.2–85.8 ms | 1.714–1.736 s | 369,554,148 |
| B4 | 0.173–0.183 ms | 85.4–86.3 ms | 1.742–1.753 s | 353,488,752 |
| B7 | 0.185–0.188 ms | 85.6–86.7 ms | 1.727–1.739 s | 365,194,260 |

The compact CUDA kernel is faster in the isolated synchronized matvec. B4's 15,930,880-byte payload is about 51.0% of the original standalone pair. Complete B4 grows by 372,112 bytes because the original receiver c stays resident and the block also has a selector, a shared bank, and a generator. It is about 0.11% larger overall. B7 grows by about 3.42%. Peak PyTorch allocation during the source-only lifecycle was about 874 MiB for historical CAR and B4, and 961 MiB for B7. The full-frame medians give no practical speed advantage. The inherited graph/camera/decoder costs dominate this frame path. The diagnostic dense expansion and driver-level allocation samples are included in the executable trial records.

### Post-freeze diagnostic · identical native source addresses

The separate `source_probe125a.py` witness uses two unit-irradiance directions at azimuth fractions 0.10 and 0.90 inside original input address 35. Both have identical native instructions to the matrix: the same unit one-hot. Local planar ER produces output differences (relative L1) of 24.0%, 67.2%, and 51.4% on material IDs 0–2. Independent output quadrature differences are 0.46%, 3.85%, and 1.42%. Material IDs 3–5 produce identical outputs. For materials 1 and 2 the strongest output address remains 43, but the response around it changes. Under pooled absolute L1, any deterministic operator that receives this unchanged source incurs at least 33.5% and 25.7% error across the two sharp cases, respectively. This isolates pre-operator information loss under a controlled planar incident field. It does not quantify what fraction of the camera residual it explains. The source contract, training, and stopping rules were kept as frozen.

### Post-freeze diagnostic · peak precision and rank limit

The largest fitted-data-independent cell in each sharp material was selected from the original held matrix. Two 65,536-draw reruns put red response at 22.35–22.81 for material 1 at (out 12, in 4), versus 17.31–73.23 from the original two 256-draw halves. Material 2 at (out 5, in 13) measures 8.069–8.075 versus 9.24–12.27. The median across one-hot actions is a qualified directional comparison at the aggregate budget. The original selected peak amplitude itself is undersampled. This diagnosis carries no change to the frozen fits or decision thresholds.

A post hoc singular-value bound on the held planar matrices gives best possible rank14 relative Frobenius errors of 40.3% and 35.8% for the two sharp materials when allowing signed factors. B7 gives 46.5% and 48.9% against the same reference. The one-hot advantage over the fitted nonnegative rank14 control therefore does not establish a universal approximation advantage. The native positive rank fit, objective, localized basis, and measurement support all matter.

### SSS sender, receiver and paired rendering

At N5_W0, B4/B7 lower pooled pinned-ray error from 18.31–19.83% on historical CAR to 10.21–10.27%. Matched rank16 reaches 10.46–10.49%. Original E1 errors are 13.17–14.51% historical, 5.60–5.66% matched rank16 and 5.40–5.51% functional. The functional arms do not achieve the required 10% improvement over the matched learned rank16. On sphere-origin pinned rays the historical range is 47.95–52.82%, matched rank16 reaches 38.80–40.77%, and the functional arms reach 43.73–47.68%. The sphere reference half disagreement is about 8.25%, so the observed sphere gap is not a sensor-precision-qualified general ranking.

Across the two seeds and ten registered views (4096 spp for each of two paired streams), mean near HIGH relative L1 is 2.395% historical, 2.604% matched rank16, 2.560% B4, 2.555% B7 and 2.526% for smooth7. Mean opaque HIGH L1 is respectively 1.552%, 2.080%, 1.945%, 1.917% and 1.885%. All arms miss the unmodified WL115 combined gate in 20/20 camera/checkpoint comparisons. Historical CAR has 5,623 failing R1L windows, against 31,722 matched rank16, 38,500 B4 and 27,186 B7. At N5_W0, substituting the independently traced physical sender through the native receiver raises the near HIGH error from 1.98–1.99% historical to 2.45–2.56%. The candidate event-3 error also rises despite the improved delivered E1. Global-tail error stays 2.16–2.22%, and separate event-3 and global readouts sum to combined HIGH within 2.60e−8 relative. The biggest LOW-pair mismatch is 1.22e−8.

This establishes a compatibility limit under the frozen decoder. More accurate delivered sender values coexist with a weaker HIGH result in the tested composition. The experiment distinguishes that failure from the loss of the 64-address contract. It also distinguishes relative improvement over a refitted control from passing the physical camera gate.

### Implementation and decision boundary

| Question | Status in the tested scope |
|---|---|
| Preserve the original 64-state local contract | Supported. Original direction addresses, localized entry evaluation, dense/compact equivalence, nonnegativity, exact zero, independent one-hots and source superposition all pass. |
| Compress native local response at comparable fidelity | Criterion unmet. Both functional arms lose more directional response fidelity than their lower-byte rank controls. |
| Express sharp physical response with a localized boundary | Supported on the two sampled sharp ER materials against smooth7 and the fitted nonnegative factor controls. The selected individual peak required separate precision qualification. |
| Learn reusable geometry-dependent sender parameters | Supported as bounded training and geometry-conditioned execution. Two fixed seeds and the registered pose changes reuse weights. The direct-action gains over matched rank16 are workload-dependent. |
| Improve delivery and final image | The historical sender and E1 improve on pooled SSS queries after physical retraining. Relative gains over matched rank16 miss the 10% delivery criterion. Frozen receiver compatibility limits end-to-end SSS fidelity. |
| Lower isolated sender cost | Supported for this cu128/RTX 5080 implementation and measured fixture. |
| Lower complete cost and replace historical sender | Criteria unmet. Required native state and full synchronized lifecycle remove the isolated advantage. The absolute SSS camera gate remains unmet. |

No new global parameterization or receiver recalibration was needed for the controlled adapter. A different coupling or latent contract would require the owner's decision. Hardware was a GeForce RTX 5080, driver 610.88. Primary run arrays and learned weights are under `results/fc125a/primary`. Worklog admission and runtime tests include the inherited WL124 CAR/FSR checks in `legacy_car_contracts.json` and camera replay at original WL115 address and sampling contracts.

[Reviewer HTML](../../evaluation/125A/index.html) · [Reviewer PDF](../../evaluation/125A/index.pdf) · [Evidence manifest](../../evaluation/125A/manifest.json)

### ER edit and camera close-out

The WL86 glossy comparison rendered both E2 poses for both original seed checkpoints with independent paired 256²/1,024-spp streams. The E2 masks use the original WL86 definitions at this working resolution. B7's mean HIGH L1 in the mirror-change region is 10.31% / 9.91% at T0 and 10.49% / 10.82% at T1, versus 11.83% / 11.71% and 13.15% / 12.43% for historical ER. Matched rank16 reaches 11.17% / 10.93% at T0 and 11.38% / 12.07% at T1. B7 improves every paired stream in this region against rank16. T1 event-3 error falls from 33.0% / 33.1% to 21.8% / 23.1%. The global-tail offsets persist, at 16.4% / 20.0%. Whole-image error stays around 1.3% on every arm, and maximum relative LOW mismatch is 7.78e−9.

The independent HIGH streams disagree by 13.0% at T0 and 14.9% at T1 in the same region. The common-random-number comparison and cross-split error agree on the direction of the B7 trend, but these streams do not certify the historical full-resolution quality gate. Physically substituted sender improves T0 HIGH further for seed 1 and yields 12.17–12.91% at T1. Along the actual T1 pinned panel rays, B7 still has 110–114% relative L1 versus about 105–106% matched rank16. Its delivered E1 is 6.50–6.54% versus 6.32–6.44% for the matched control. The camera ROI improvement is therefore specific to the measured composition and does not establish the required fidelity gain on the actual pinned panel paths. WL125A closes with a useful sharp-response capacity result and without meeting the replacement criteria.

Integrity verification covered 48 render streams, 16 trained heads, 83 generated artifacts and 32 camera reference assets. The independent physical ER fitting inputs took 1.49 s and the two additional sets of SSS light actions took 47.19 s on the local RTX 5080. The archived WL125 labels and required WL114 inputs are retained by SHA-256. The 16-page reviewer PDF was rendered from its HTML and each page was inspected as a raster output.
