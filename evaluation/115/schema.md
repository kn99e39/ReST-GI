# WL115 (Denoise_Reconstructor): reconstruction input schema, WL114 M against WL115 U

Both arms use the same network (`recon_r114.AMNet`: FullResNet CT-AK, 24-channel 3 × 3 stem, 216,214 parameters). Both also use the same 3 × 5 × 5 à-trous operator (dilations 1 / 2 / 4, 29 × 29 support, per-pixel softmax kernels, reflect padding) and the same native LOW / HIGH reconstruction (TOTAL = LOW' + HIGH').

Only stem channels 6–14 change.

## Stem input fields

| ch | field | meaning / units | acquisition | owner | depends on | identity dependence | mixed coverage |
|---|---|---|---|---|---|---|---|
| 0–2 | log1p LOW | camera events 1 + 2, accumulated mean, linear HDR → log1p | native frame (`frame9`), per frame | renderer | camera, geometry, light, materials, seed, spp | none | footprint radiance average |
| 3–5 | log1p HIGH | ECRO table readout at the event-2 vertex (camera events 3..K) | native frame | renderer (learned transport) | as above + transport table | none | footprint average |
| **6–14 (WL114 M)** | **coverage of shape ids 0..8** | fraction of the 4 × 4 sub-pixel centres whose primary hit is shape id c (Mitsuba shape index of the fixture: floor, 5 room surfaces, sphere, box A, box B) | guide pass, 4 × 4 lattice | renderer's scene **indexing** | camera, geometry, **scene object list and its order** | **absolute: slot c = shape c**. A relabeling changes the input. Ids ≥ 9 are dropped. Another scene needs a new channel count or a manual mapping. | exact per-shape fractions |
| **6–14 (WL115 U)** | **SCF-9** | v, S, A_E, A_S, A_SE, A_SW, Rg2, Rg4, Rg8 (same-surface probabilities, see below) | the same guide pass's key buffer → fused SCF-9 kernel | renderer's surface **relation** only | camera, geometry, surface segmentation | **none**: only key equality is used, so the input is bitwise invariant to any relabeling and to the number of scene surfaces | exact fractions enter S and A; > 2 surfaces handled exactly (fallback) |
| 15–17 | mean normal | camera-facing geometric normal, mean over hit sub-samples | guide pass | renderer geometry | camera, geometry | none | average of the participating normals |
| 18 | depth / 5 | mean hit distance over hit sub-samples, m / 5 | guide pass | renderer geometry | camera, geometry | none | average (no miss contribution) |
| 19 | log2(ESS) / 11 | effective spp of the input | frame metadata | renderer | spp | none | — |
| 20–22 | reflectance (mean) | evaluated diffuse reflectance of the hit surface, mean over hit sub-samples. SSS: lam_0 of the patch's material state (the sphere carries its medium albedo). LR3: `BSDF.eval_diffuse_reflectance` with textures evaluated at the hit uv. | guide pass | renderer materials | camera, geometry, materials (not light) | none (values, never ids) | linear footprint mixture |
| 23 | reflectance std | sub-sample std of the reflectance luminance (texture / material edge indicator) | guide pass | renderer materials | as above | none | non-zero where reflectance varies inside the footprint |

The valid / hit fraction is explicit in U (channel 6, `v`). In M it is implicit as the sum of the coverage slots, except that shapes with id ≥ 9 are dropped.

## SCF-9 definition

Notation:
- keys(s), for s in the m = 16 sub-samples of pixel p: the renderer's surface key of the primary hit (−1 for a miss);
- c_p(k): the fraction of p's sub-samples whose key is k (misses are never counted);
- R(·): the CT-AK operator's reflect index map.

| ch | name | definition |
|---|---|---|
| 0 | v | Σ_k c_p(k): hit fraction |
| 1 | S | Σ_k c_p(k)²: two random sub-samples of p hit the same surface (S = v² when pure, smaller when mixed) |
| 2–5 | A_E, A_S, A_SE, A_SW | Σ_k c_p(k) c_q(k) with q = R(p + o), o = (0, 1), (1, 0), (1, 1), (1, −1): same-surface probability with the distance-1 neighbour (direction-resolved; the 3 × 3 stem also sees its neighbours' values, so all 8 neighbours are covered) |
| 6–8 | Rg2, Rg4, Rg8 | mean of A over the 8 dilated 3 × 3 positions at radius r = 2, 4, 8 (the tap radii of the three CT-AK passes) |

Every value is an exact integer count / 256 (rings: / 2048). It is bitwise identical between the torch reference and the fused Triton kernel.

## Surface-information ownership

```
renderer (frozen)                       scene adapter (per scene, no learned parts)          reconstructor (scene-independent)
-----------------                       ------------------------------------------          ---------------------------------
native frame  ------------------------>  LOW = e1 + e2, HIGH = table readout  ------------>  log1p LOW / HIGH, log2 ESS
primary hits on a 4x4 lattice --+---->  surface key per sub-sample (relation only) --SCF-9->  9 surface slots (fixed size)
                                +---->  geometric normal, hit distance  -------------------->  normal (3), depth / 5
                                +---->  evaluated diffuse reflectance  -------------------->  reflectance mean (3) + std (1)
                                        SSS: lam_0 of the patch material state
                                        LR3: BSDF.eval_diffuse_reflectance (textures)
```

The adapter translates native quantities only. It holds no object vocabulary, no channel mapping and no LR3-specific channel. Supporting a new scene requires a key per hit and an evaluated reflectance, nothing else.

## Information retained and discarded (relative to WL114's coverage slots)

**Retained:**
- hit fraction;
- within-pixel mixedness;
- exact same-surface relations to all 8 distance-1 neighbours;
- same-surface fractions of the operator's tap rings at radii 2, 4 and 8;
- any number of scene surfaces.

**Discarded:**
- absolute surface identity and class (which object; for example the SSS sphere). This is carried only indirectly, by the material descriptor.
- the exact composition of a mixture beyond S and A. For example, {a: ½, b: ½} and {c: ½, d: ½} are indistinguishable in isolation.
- the direction of correspondence beyond radius 1;
- correspondence at non-ring offsets and beyond radius 8. An occluder wider than 8 px hides the identity of the surface on its far side.

**Not invariant:**
- mesh splitting or merging. A split surface becomes two surfaces, so correspondence lives at the renderer's shape granularity.
