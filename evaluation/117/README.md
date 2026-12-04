# evaluation/117 — WL117 (Denoise_Reconstructor): current Main compatibility and experimental integration

Reviewer package for [WL117 (Denoise_Reconstructor)](../../docs/worklogs/117_WORKLOG_CURRENT_MAIN_COMPATIBILITY_AND_EXPERIMENTAL_INTEGRATION.md). Branch-local numbering: Main's `evaluation/117` (`ecro_lr3_adapter`) is a different batch.

| file | content |
|---|---|
| [integration_plan117.md](integration_plan117.md) | proposed Main integration change set: files, interface changes, tests, activation policy, conflict risks, rollback, eligibility (proposal only) |
| [contracts117.md](contracts117.md) | information fields (meaning, ownership, layout, acquisition, dependencies, invalidation), cache contract, resource lifetime |
| `upstream__manifest117.json` | integration manifest: commits, imported files, dependency trees, checkpoints, exclusions, rollback |
| `information_flow.png` | transport / reconstruction information-flow diagram |
| `tables.md` | verdicts, compatibility matrix, tests, RAW overhead, transfer, utility, contracts, cost, frontier routes, budgets, cold start |
| `images_<scene>_<view>.png` | RAW / U / G / T / D outputs through the integrated pipeline, reference, error and bias maps |
| `timing_frames.png`, `frame_breakdown.png`, `resolution_scaling.png`, `first_frame_after_invalidation.png` | timing tables as figures (median wall clock; p99 marks) |
| `quality_performance.png` | measured quality vs latency per mode and spp, with the 10 / 15 / 20 ms budgets |
| `analysis__analysis.json`, `analysis__verdict.json` | the analysis and the frozen-mapping verdicts |
| `timing__timing_<scene>.json` (+ attempts) | final timing records (environment, exclusivity, raw samples) |
| `tests__test_<scene>.json`, `native_main__*.json`, `auth__auth.json`, `refs_check_*.json` | native qualification, integration tests, authentication, reference identity checks |
| `evidence_sha256.json` | sha256 of every evidence file on the Main host (and the labeled pre-freeze development files) |
| `gpu_watch_*.txt` | nvidia-smi samples during the evidence jobs |
| `manifest117E.json` | provenance and sha256 of every file in this folder |
