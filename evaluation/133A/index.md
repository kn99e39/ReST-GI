# WL133A reviewer package

[HTML edition](index.html) · [PDF edition](index.pdf)

The worklog records the experimental freezes, qualification procedure and scoped verdicts. The machine-readable metrics link each summary to hashed raw evidence. All timing comparisons use the local RTX 5080 and the workload specified for that row. [Worklog](../../docs/worklogs/133A_WORKLOG_FIDELITY_PRESERVING_EXECUTION_OPTIMIZATION.md) · [Metrics](metrics.json).

## Execution paths

```mermaid
flowchart LR
    L[Current light] --> Encoder[WL126D light encoder]
    Encoder --> Sender[Sender contraction]
    FP[Original per-call sender kernels] --> Sender
    Cache[A: frozen sender kernels] --> Sender
    Sender --> Full[Original full functional output]
    Sender --> Restricted[C: current CSR demand and restricted output]
    Full --> Q[Original coupling and incident projection]
    Restricted --> Q
    Q --> Recv[Receiver contraction and current albedo]
    RW[A: frozen receiver weights] --> Recv
    Geometry[Current E2 geometry] --> Build[B: half-A and native rebuild]
    Build --> Q
    Recv --> Camera[Original HIGH and RAW readout]
    Geometry --> N[B: resident native geometry state]
    L --> N
    N --> Camera
```

```mermaid
flowchart LR
    RGB[Fixed-support source RGB] --> Rebuild[Original full receiver-map rebuild]
    Geometry[Current optical geometry] --> Basis[Unit-RGB construction and channel absorption]
    RGB --> Scale[E2: recomposition at fixed support]
    Basis --> Scale
    Rebuild --> Maps[FIX and BOUNCE receiver maps]
    Scale --> Maps
    Maps --> Frame[Original path-family frame assembly]
    E1[E1: reuse within the smooth camera response call] --> Frame
```

## Fidelity views

The paired render checks use the original sample schedules. Each row shares one display exposure between the previous qualified control and the retained output. The residual panels show the largest absolute RGB difference per pixel, with an independent scale.

![E2 held-light fidelity](functional_fidelity.png)

![B_SPH colour-edit fidelity](optical_fidelity.png)

## Timing evidence

![Execution timing](timing.png)

![Measured savings by update stage](update_waterfall.png)

| Interval | Original | Retained | Matched speedup |
|---|---:|---:|---:|
| E2 D3_FF source update, including 16 spp readout | 60.97 ms | 27.49 ms | 2.22× |
| E2 T0→T1 edit, including both rebuilt coupling backends and D3_FF readout | 5.370 s | 2.675 s | 2.01× |
| B_SPH learned camera side, 512 × 512 at 32 spp | 1.202 s | 1.020 s | 1.18× |
| E1_COL full fixed-support update, V0 at WL133 samples | 50.779 s | 3.044 s | 16.68× |

The C2 colour update had one complete original-camera observation and two independent E1-only controls at 50.326 and 50.329 s. The warm E1+E2 range was 3.035–3.050 s. Starting cold, the unit map basis took 47.486 s to construct and occupied 283.1 MB for one source. The rigid full-map update still took 51.144 s with E1.

The E2 freeze retained 44.5 MB for the shared sender and receiver. Stage C reduced full/evaluated/demanded coefficient counts from 282,240/282,240/29,160 to 282,240/102,420/29,160 on the dense backend, and to 282,240/32,310/2,644 on the native backend. The additional demand plans occupied 24.1 MB and 92.1 kB respectively.

## Remaining runtime work

| Workload | Largest measured remaining cost on its path |
|---|---|
| Warm E2 chain | Incident projection, 1.542 ms dense and 1.378 ms native |
| E2 source update | Historical 16 spp readout, about 19 ms |
| E2 geometry update | Half-A tracing and current geometry preparation |
| B_SPH warm source edit | Full camera and room readout, about 3.0 s after recomposition |
| Rigid optical edit | Full optical receiver-map rebuild |

Stage D's traced readout had five GPU launches and 4.72 MB of CUDA copy traffic in both arms. GPU busy time was 1.171 of 19.876 ms originally and 1.174 of 19.696 ms in the candidate. Host-side synchronization calls fell from 28 to 24. The timing result was neutral, and the cumulative run retained the original readout.

The supplementary B_SPH V1 complete camera-only frame took 3.159 s originally and 2.979 s with E1. In the separately instrumented E1 camera-excursion range, the smooth chain took 632 ms and continuation 306 ms, including 253 ms of native walking. The rigid audit found that all 10,400 shared domain-first lanes in the first camera chunk changed their object-local entry points after the sphere moved.

## Reproduction

Run from the repository root with the original WL133 legacy environment. The original freeze is `9b587204`. The witness configurations come from WL126D Stage D/E and WL130A. The [protocol](../../experiments/ecro_exec133a/protocol.json) records the comparison rules and holdouts. The [E2 controls](../../experiments/ecro_exec133a/optical_e2_controls.json) record the seed, source and radiance controls.

Apply the WL133 GPU gate before each GPU process and let it exit before starting the next one.

```powershell
$legacy = 'external/8dna26/.venv-cu128/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:D01_LOOP_RECORD = '0'
& $legacy -c "import sys;sys.path.insert(0,'experiments/ecro_prof133');import common133 as c;assert c.gate()['ok']"

& $legacy -u experiments/ecro_prof133/h2_133.py base results/exec133a/baseline/functional_base.json
& $legacy -u experiments/ecro_prof133/opt133.py base results/exec133a/baseline/optical_base.json
& $legacy -u experiments/ecro_exec133a/run_functional.py a results/exec133a/primary_a --full-spp
& $legacy -u experiments/ecro_exec133a/run_functional.py b results/exec133a/primary_b --full-spp
& $legacy -u experiments/ecro_exec133a/run_selective.py results/exec133a/primary_c
& $legacy -u experiments/ecro_exec133a/run_readout.py results/exec133a/primary_d/stage_d.json
& $legacy -u experiments/ecro_exec133a/run_optical.py e1 results/exec133a/primary_e1
& $legacy -u experiments/ecro_exec133a/run_optical.py e2 results/exec133a/primary_e2
& $legacy -u experiments/ecro_exec133a/run_cumulative.py results/exec133a/functional_final.json
& $legacy -u experiments/ecro_exec133a/profile_retained.py edit results/exec133a/edit_detail.json
& $legacy -u experiments/ecro_exec133a/profile_retained.py camera results/exec133a/camera_final.json
```

Stage D's separate NVTX trace uses Nsight Systems 2026.1.3 with `--trace=cuda,nvtx --sample=none --cpuctxsw=none` and `run_readout.py --trace`. Export its `.nsys-rep` to SQLite and run `trace_readout.py readout.sqlite trace_summary.json`. The trace summary counts GPU work inside the matched NVTX ranges. The uninstrumented timing reports support the stage comparison.

Rebuild this package from the raw reports and images using `review.py results/exec133a evaluation/133A` in the legacy environment.
