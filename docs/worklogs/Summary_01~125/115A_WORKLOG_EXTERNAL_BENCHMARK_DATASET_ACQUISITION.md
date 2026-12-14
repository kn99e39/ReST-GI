# Worklog — External Benchmark Dataset Acquisition (2026-11-30)

> **Renumbered (owner decision, 2026-11-30).** This worklog was filed as the non-numbered `XDS_WORKLOG_EXTERNAL_BENCHMARK_DATASET_ACQUISITION.md`; the owner assigned it the suffix number **WL115A** for management. Only the file name and the reviewer folder changed (`evaluation/external_datasets/` → `evaluation/115A/`, file contents and hashes unchanged). The text below is the original record; where it says "non-numbered", read WL115A. Scope and verdict are unchanged.

**Batch class.** Non-numbered infrastructure batch (owner brief, 2026-11-30). It is not an architecture hypothesis.
- No ER / ECRO / SDM code, checkpoint, reference or experiment was touched.
- WL114C (LabServer69) and WL116A (local GPU) were not interfered with. All work used CPU, network and disk; the only rendering was CPU previews.
- Branch `ecro_lr3_adapter`; no new branch or worktree.

**Architecture verdict:** NOT APPLICABLE (dataset acquisition batch).

## 1. Implementation facts

**Living records**
- [docs/datasets/README.md](../datasets/README.md): the three dataset categories, the external-benchmark policy and the storage layout.
- [EXTERNAL_BENCHMARK_REGISTRY.md](../datasets/EXTERNAL_BENCHMARK_REGISTRY.md): the canonical registry.
- [external_p2_candidate_inventory.md](../datasets/external_p2_candidate_inventory.md): P2 leads.

**Tooling.** `datasets/external_benchmarks/`:
- `sources.json`;
- `acquire_external.py`;
- `inspect_external.py`;
- two Blender inspection scripts;
- `manifests/` with one JSON per source (per-file size + SHA-256);
- `inspection*.json`.

The folder is named `external_benchmarks` because the repository's `.gitignore` ignores every `external/` directory.

**Storage.** `C:/Users/dna10/ReST-GI-Datasets/external/` (`original/`, `inspection/`; `derived/` is unused), 3.8 GB, against a declared budget of 20 GB.

## 2. Measurements

**Acquired** (archives + extracted + pinned clones): 2,826 files, 3.54 GB.

| Source | Files | Size | Version / hash |
|---|---|---|---|
| Bitterli veach-ajar (Mitsuba 3 / pbrt-v4 / Tungsten) | 25 / 24 / 24 | 20 / 38 / 12 MB | zip sha256 70f1cf84… / 1b70cbc7… / 448130c7… |
| Bitterli classroom (Mitsuba 3 / pbrt-v4 / Tungsten) | 88 / 87 / 86 | 40 / 21 / 10 MB | a421390a… / c921202e… / 91b4b698… |
| Bitterli dining-room, living-room-3 (Mitsuba 3; authentication bases) | 61 / 44 | 51 / 97 MB | 46425c5a… / 44320268… |
| ORCA Bistro v5.2 | 642 | 1.72 GB extracted (894 MB zip) | 0d50e3c7… |
| neural-vertex-features | 403 | 216 MB | commit 178482b |
| dynamic-neural-radiosity | 83 | 184 MB | commit 010d39a |
| ReSTIR_PT | 1,259 | 91 MB | commit 8d12332 |

**Registered in place** (not duplicated):
- LR3 in `TransGI-Reproduction-data`: 49 files.
- The two pre-existing working clones `C:/Projects/DNR` and `C:/Projects/ReSTIR_PT`.

**Listed only:** RTXGI-Assets Bistro glTF, 394 files, 2.44 GB.

**Integrity.**
- Every zip passes `testzip`.
- The extracted file counts equal the member counts.
- A full re-run of `acquire_external.py` re-hashed everything: INTEGRITY_OK for all 15 acquired or registered entries.

**Scene loading**
- Mitsuba 3.6.4, `scalar_rgb`, CPU: 10 of 10 scene descriptions load, with 0 missing referenced files:
  - DNR dining;
  - NVF dining, NVF Veach static, NVF Veach dynamic;
  - the four Bitterli scenes;
  - the TransGI LR3 and dining copies.
- CPU previews: 8 spp, original camera, 0.9–1.6 s each. The LLVM backend is unavailable in that venv (no LLVM-C.dll).
- Bistro: the 3 FBX files import in Blender 4.5.4 (3–6 s each), with 0 missing images.
- The ReSTIR PT pyscenes were not loaded: no Falcor build was exercised.

## 3. Observations

1. **CRLF caveat.** The pre-existing `C:/Projects/DNR` and `C:/Projects/ReSTIR_PT` are `core.autocrlf=true` working clones, so their text assets (OBJ, pyscene) are CRLF-converted on disk.
   - A first comparison therefore reported 52 "differing" DNR meshes.
   - After CR stripping, or with the pristine `autocrlf=false` clones, they are byte-identical to Bitterli.
   - The pristine clones are now the authoritative copies; the working clones are recorded as non-authoritative.
2. **Dining Room exists in three distinct versions.** All share byte-identical meshes and textures with Bitterli `dining-room.zip`:
   - **DNR:** one-sided diffuse walls and artwork, 1024², depth 8, an extra `picture3.png`, `animation.json` with 7 variables.
   - **NVF:** the wall rectangle replaced by an OBJ, walls one-sided, the same animation entries with a different inactive camera.
   - **Bitterli / TransGI copy:** the scene XML byte-identical to Bitterli.

   They are recorded as separate datasets; none is merged.
3. **Veach Ajar exists in four distinct versions**, plus formats:
   - **Bitterli:** Mitsuba 3, pbrt-v4, Tungsten.
   - **NVF static:** roughness 0.1 → 0.25 on one GGX, light radiance 1000 → 500.
   - **NVF dynamic:** dielectric pot → roughplastic; door / pot / floor-colour parametric animation.
   - **ReSTIR PT:** Falcor StandardMaterial re-authoring, split and extra meshes, keyframed door animation.

   The ReSTIR PT and NVF animations are different sequences.
4. **LR3 is authenticated.** The scene XML and all 42 common files of the existing local copy are byte-identical to the current Bitterli `living-room-3.zip`. ReST-GI's experiments use the TransGI conversion `scene_transgi.xml` (glass removed, sphere light meshed). The TransGI paper releases no dynamic sequence; its dynamic tests are qualitative.
5. **Bistro's animations are embedded in the FBX** (v5 changelog: "Embedded camera path and lights into FBX"). Blender's importer finds:
   - Interior and Interior_Wine: camera paths only;
   - Exterior: a camera path plus 13 rigid wind rotations of lanterns and string lights.

   No other object animation was found. Falcor's interpretation of the timing was not checked.
6. **Original animation semantics** (read from the definitions, not from file names):

   | Dataset | Material change | Lighting change | Rigid motion | Camera motion | Articulated / non-rigid |
   |---|---|---|---|---|---|
   | DNR dining | yes | env rotation | translations | inactive | none |
   | NVF Veach | floor colours | none | door rotation + pot translations | inactive | none |
   | ReSTIR PT Veach | none | none | door rotation | static camera | none |
   | Bistro | none | none | Exterior wind rotations | camera paths | none |
   | Classroom, LR3 | static | static | static | static | static |

   The publications' exact evaluation trajectories (which v values or frame ranges) are UNAUTHENTICATED where the repository does not state them (DNR, NVF).

## 4. Interpretation (compatibility; anticipated, nothing implemented)

**Already usable.** Only LR3, in its TransGI conversion, is loadable by ReST-GI today, through the qualified adapter with Ref-65 / Ref-7.

**Missing semantics.** Every other dataset needs at least one capability the WL102 adapter contract lacks:
- env-map emitters: Dining Room, Classroom, Bistro Exterior;
- dielectric or transmission: Veach Ajar pot, Bistro glass;
- Mitsuba primitives: rectangle and sphere shapes;
- the Falcor pyscene and FBX / DDS formats: ReSTIR PT, Bistro;
- parameter-animation playback;
- for Bistro, very likely the int16 patch-id limit (> 32,767 patches) at 1–2.8 M triangles.

**Qualification.** No external dataset other than LR3 has a qualified physical reference.

## 5. Unresolved questions (owner decisions)

1. Which datasets proceed to adapter and qualification batches. **No suite is selected here.**
2. The RTXGI-Assets Bistro glTF has no repository license file; it is not acquired.
3. The publications' exact evaluation trajectories for DNR / NVF (v values over time) are not stated in the repositories.
4. P2 items that are only leads:
   - Active Exploration (Inria license, Mitsuba 2);
   - the 8DNA asset bundle (license unresolved);
   - NRC's Zero Day animation content.
5. Should LR3's original (glass + media) version ever be the benchmark instead of the TransGI conversion?

## 6. Reproducibility

```
python datasets/external_benchmarks/acquire_external.py           # any Python 3 with curl and git on PATH
<TransGI venv python> datasets/external_benchmarks/inspect_external.py --preview
"Blender 4.5/blender.exe" -b --factory-startup --python datasets/external_benchmarks/inspect_bistro_blender.py -- <Bistro_v5_2 dir> <out.json>
```

**Environment**
- Windows 11, git 2.51.2, curl (Git for Windows).
- Mitsuba 3.6.4: `C:/Projects/TransGI_Reproduction/.venv`.
- Blender 4.5.4 LTS.

**Failed or adjusted attempts** (all recorded, none hidden):
- the first inspection run used the wrong Bitterli XML name (`scene_v3.xml` is the Mitsuba 3 file);
- the Bistro inspection first received an MSYS path;
- LLVM previews were unavailable, so `scalar_rgb` was used;
- the first DNR / ReSTIR PT registrations were CRLF working clones, replaced by pristine clones.

The ORCA download URL issues a time-limited signed redirect. The signature is not stored.

**Commit.** The batch's files are committed with this worklog on `ecro_lr3_adapter`.
