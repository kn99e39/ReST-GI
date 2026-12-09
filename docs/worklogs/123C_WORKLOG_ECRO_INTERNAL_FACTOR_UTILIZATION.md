# Worklog - WL123C ECRO Internal Factor Utilization

## 1 Question and scope

The 2026-12-09 owner brief assigns WL123C to the WL123 lineage. It tests two bounded uses of the frozen ECRO internals after
WL123B's negative same-state radiance interpolation. The owner approved the local RTX 5080. No new weights, rank, source
resolution, output resolution, learned residual or production code changes are in scope.

The starting dielectric HEAD was `164e9f18`. The main-branch inspection pointer was `ebe71411`. WL123B's frozen
A_STOP remains historical evidence. The current work is on the existing `d01` worktree.

## 2 Stage A implementation and semantic audit

- [ECRO v0](../../experiments/ecro86/model86.py) concatenates the physical bin-centre direction and a learned 13-component bin
  embedding with the patch token. The outgoing and incoming heads produce separate positive factors. The token contains
  geometry/material information and message passing over discrete flight relations. Training evaluates predicted final HIGH;
  it does not directly regress pointwise Bq or the receiver incident E1.
- [WL112](../../experiments/ecro_sss112/model112.py) uses the mean of the shared sub-patch head as the intermediate coarse
  factor. Its sub-patch parameters participate in intermediate transport through that mean. This is the exception to the claim
  that refined factors are used only at final readout. The exact-address sub-patch response to u still lacks separate labels.
- [WL113](../../experiments/ecro_sss113/model113.py), [WL115](../../experiments/ecro_sr115/model115.py) and the
  [Gen117 path used here](../../experiments/ecro_rt117/gen117.py) generate distinct coarse a, dense a_sub and active a_ch heads.
  Coarse a contracts with u for Bq and with y at the final coarse decoder. Dense and child factors contract with y in the
  released path. The WL115 OWN training losses supervise single-flight output and higher-order output against f2 and fhF for
  each supported decoder. In particular, the supervised single-flight child image is a_ch applied to c-transformed E1.
  There is no direct child supervision against a_ch applied to source activation u. The common latent dimension makes the
  proposed contraction well-defined and source-linear. Its first-event accuracy requires measurement.
- The relation builder computes actual world intersections and ray directions. Gen117 consumes hit IDs and direction bins.
  WL123C captures the local direction and exact CAR parent/child coordinates while constructing the same native rays.
  It reproduces the legacy hit/bin records before candidate evaluation and times the retained metadata path separately.
- WL115 CAR1/CAR2 are trained SSS-room checkpoints with dense and child heads (24,000 training steps each). WL86 8601/8602
  are trained coarse checkpoints on the sharp glossy fixture. The dielectric line contains oracle/EXC tables and fixed-geometry
  free-factor experiments. Those results do not establish compatible, qualified trained ECRO dielectric checkpoints.
  WL123C performs no new dielectric fit.

## 3 Frozen comparisons and preflight

H1 holds the patch token fixed, uses the actual world direction projected into the sender's existing local frame, and
interpolates only the learned bin embeddings before reevaluating the unchanged outgoing head. Azimuth wraps and the last
half-bin blends to its ring mean at the pole. The baseline is used behind the trained patch-centre hemisphere. Tests cover
the original bin centres, normalisation, seams, unit directions and source superposition. The matched linear factor and
radiance controls have the same interpolation weights and fixed u, so their outputs must agree.

H2 uses the existing dense/child heads with u at the original exact spatial address and retains the native CAR blend on active
children. Coarse sender, native refined final only, refined intermediate with coarse final, and refined intermediate with native
final are compared. H1 and H2 are independent. Both retain the original weighted geometry flight, c and global response.

The physical reference evaluates the one-event sender at the actual relation hit and uses the unchanged flight weights to
form a component-matched E1. WL115 uses the contact-valid renderer. The second-event ballistic term is outside this reference.
WL86 uses the renderer with the existing frozen local ER. The two FRESH WL115 fixtures N5 and N6 and the WL86 held-out E2_T1
stress fixture were fixed before primary evidence. The original 3% WL115 camera tests are used for camera interpretation.
No dielectric 0.05 criterion is transferred to these fixtures.

Development ran on F0/F1 and WL86 E1_T0. At F0, all 524,651 valid relation rays reproduced the native hit/bin addresses.
The learned-bin-centre and equivalent post-head controls reached relative L1 of 2.97e-8 and 4.25e-8. The renderer reproduced
the native final reduction to the numerical floor. After batching independent PCG sequences at the pinned SSS hits, F1
reference split disagreement fell to 0.123 in the measured E1 target at 256 paths per half. The direct per-ray split
disagreement was 0.286 and is reported separately. The E1 precision threshold is 0.20. Each tested gain must also be present
against both independent physical halves. N7 W0 exercised one original-scale two-seed camera readout, at 6.46–7.95 s per seed.

The [frozen protocol](../../experiments/ecro_if123c/protocol123c.json) records checkpoint hashes, seed sources, candidate
definitions, primary fixtures, evaluation rules and original archived image inputs. Primary results are stored in
`results/if123c/primary/` in worktree `d01`.
