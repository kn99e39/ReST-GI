# External benchmark acquisition tooling

Category 1 (External Benchmarks) of `docs/datasets/`. The human registry is `docs/datasets/EXTERNAL_BENCHMARK_REGISTRY.md`.

| File | Role |
|---|---|
| `sources.json` | every source: id, kind (archive / git / registered_local / git_listing), URL, pinned commit, notes; storage root and budget |
| `acquire_external.py` | resumable download + SHA-256 + extraction / pinned clone (core.autocrlf=false) / in-place registration / remote listing; writes `manifests/<id>.json`; a re-run verifies integrity against the previous manifest |
| `inspect_external.py` | Mitsuba 3 scene summaries, version comparisons, animation summaries, load test (scalar_rgb) and optional CPU previews -> `inspection.json` (run with the Mitsuba 3.6.4 TransGI venv) |
| `inspect_bistro_blender.py`, `inspect_bistro_anim_blender.py` | Bistro FBX inspection in Blender 4.5 background mode -> `inspection_bistro*.json` |

Large assets live under `C:/Users/dna10/ReST-GI-Datasets/external` (never committed). Originals are never modified; derivatives go to `derived/`.
