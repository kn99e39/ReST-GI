# Worklog — Native Parent Patch Visual Diagnostic (2026-12-11)

## Scope

WL126A is a suffix diagnostic to WL126. It visualizes the active native parent-patch partition
on N5, N7, and E2 T1, and uses E2 T0 as the companion static glossy state. It does not change
patching, relation sampling, thresholds, weights, or transport code.

## Implementation fact

The images use the same 25 cm parent-patch implementation used by the WL126 path:
`MeshGeom` in [mesh102.py](../../experiments/ecro_lr3_102/mesh102.py) groups exact clipped
triangle pieces by object, dominant-normal class, and world grid cell. The SSS scenes use
`Ctx115`/`patch_of`, and the E2 scenes use `pt86.Ctx`/`patch_of`.

Primary rays are generated with the existing camera definitions. Every hit receives the exact
patch ID returned by `patch_of`; patch boundaries are edges where adjacent primary hits differ.
No screen-space mesh segmentation or hand approximation is used.

## Scenes and views

- N5: W0, 512 x 512
- N7: W0, 512 x 512
- E2 T0: existing camera, 256 x 256
- E2 T1: existing camera, 256 x 256

Beauty images are existing reference outputs from the WL125/WL126/WL115 result set. The script
does not rerender or change scene semantics.

## Artifacts

Generated under [evaluation/126A/](/C:/Projects/ReST-GI/evaluation/126A):

- full beauty / partition / boundary composite per scene
- N5/N7 near-sphere, Box B, and near-floor ROI overlays
- E2 T1 glossy-panel and companion T0/T1 ROI overlays
- `summary.json`
- `provenance.json`

## Run

```powershell
$py = 'external/8dna26/.venv-cu128/Scripts/python.exe'
& $py -u experiments/ecro_dft126/patch_visual126.py evaluation/126A
```

## Interpretation

The visualizations show a regular 25 cm / face-class parent lattice. In N5 and N7, the sphere
occupies only 32 patches and the contact/floor region crosses the fixed floor grid. The sphere
is visually divided by latitude/longitude-style boundaries into a small number of broad
regions, but the near-contact crop is not blank or obviously under-addressed.

The E2 panel uses 42 patches and its sharp panel region is covered by several neighboring
patches rather than falling across only one or two isolated cells. Wall/ceiling partitions
remain regular despite strong perspective foreshortening.

This evidence does not establish that patch granularity is absent. It is consistent with the
WL126 result that relation coverage/quadrature and native table integration are more direct
visible suspects than a grossly missing parent partition. The patch layout should remain
unchanged unless a future relation redesign first demonstrates that finer or irregular cells
are needed at a specific receiver/source support.

## Limitations

- Beauty references are existing same-view outputs, not new rerenders.
- The SSS map is a primary-ray hit assignment, so backfacing/interior visibility is not
  represented by false-color fill.
- The E2 T0/T1 map uses the existing 256-pixel camera output; it is sufficiently close for
  partition inspection, not sub-pixel coverage measurement.

## 2026-12-11 amendment — LR3 and BMW27

The diagnostic is extended to the two practical scenes requested in the amendment.

- BMW27: the exported `scene_v2`, all six Blender beauty references and the active
  `MeshGeom.patch_of` replay are available. The primary-ray diagnostic now has exact
  false-color patch partitions and boundary overlays for all six cameras.
- LR3: the existing V0 beauty reference and `geometry.npz` summary are admitted. Exact
  view-space partition extraction is blocked in the 3.5.1 runtime currently used for the
  bounded check: the LR3 scene context did not complete PMF construction. This is a runtime
  compatibility stop, not a patch-layout conclusion. The LR3 report is therefore limited and
  no approximate screen-space partition is substituted.
