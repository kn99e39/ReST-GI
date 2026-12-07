# evaluation/118A — Denoising Track experimental Main integration (reviewer package)

This folder belongs to the integration record [WL118A](../../docs/worklogs/118A_WORKLOG_DENOISING_TRACK_EXPERIMENTAL_MAIN_INTEGRATION.md). It was filed as `evaluation/XRI/` and renamed when the record was renumbered (owner decision, 2026-12-07); the evidence files and their hashes are unchanged.
- It holds reviewer copies (small JSON) of the evidence written by the frozen validation chain on the Main host (`C:\Projects\recon_xri\out`, 2026-12-05 02:26–02:36).
- [`manifest_xri_evaluation.json`](manifest_xri_evaluation.json) gives each copy's source and sha256. 30 / 31 equal the Main-host evidence hashes; the 31st is the hash list itself.
- `analysis__evidence_sha256_xri.json` lists the sha256 of every raw result file, including the native `.npz` dumps that stay on the host.
- **Hash basis.** The Main host writes CRLF; the repository's `text=auto` rule commits these JSON copies LF-normalized. Compare a checked-out copy with the manifest's `sha256_lf_normalized`. The Main-host hash is `sha256`.

| File | Content |
|---|---|
| `analysis__verdict_xri.json`, `analysis__analysis_xri.json` | Output of the frozen analysis (`validation/analyze_xri.py` in V `aa26f5c6`), unchanged |
| `posthoc_n2_xri.json` | **Labelled post hoc** correction of the N2 comparison (`experiments/ecro_recon_xri/evidence/posthoc_n2_xri.py`); see the record §7 |
| `id_before__identity.json`, `id_after__identity.json` | Trees A / C / D vs their git blob lists; checkpoint store vs the manifest; WL117 evidence manifests (unchanged) |
| `n1_{A1,A2,C1}_{lr3,sss}__up.json` | Native dump metadata: module provenance, build / input hashes, versions. The arrays are on the host |
| `n2_{A,C}__main_test117_lr3.json`, `n2_{A,C}__main_bench117_rep.json` | Main's own tests in A and C |
| `n6_{sss,lr3}__rawonly_*.json` | RAW-only fresh-process session |
| `f_{sss,lr3}__focused_*.json` | Focused integration regression: RAW equivalence, RNG, activation, loading, scene independence, invalidation, camera cycling, descriptor and TCK equivalence |
| `r4_{C,D}_{sss,lr3}__test_*.json` | The qualified WL117 harness `test_r117`, in C and D′ |
| `r5a_C__equiv_synthetic_xri.json`, `r8_C__devcam_lr3.json` | WL116A synthetic TCK equivalence; LR3 camera-input check |
| `rp_{dump,check}_{sss,lr3}__replay_*.json` | Reconstruction replay: C (public API) and D′ (qualified `pipe_r117`) vs the stored WL117 arrays, C vs D′, and identical-input reconstruction |
| `t1_lr3__rawqc_lr3.json`, `t2_sss__rawqc_sss.json`, `xri_raw_timing.png` | RAW-overhead sanity campaigns: all blocks and checks; raw distributions |
