# CoFLO

CoFLO develops composable functional light transport. The transport contract defines how intrinsic material response, geometry-dependent coupling and camera readout interact. [Current architecture](docs/Architecture.md)

## Framework source

| Package | Responsibility |
| --- | --- |
| `coflo.geometry` | Object-local convex domains, rigid transforms and visibility |
| `coflo.materials` | Dielectric, surface and medium response kernels and descriptor conditioning |
| `coflo.lighting` | Point and finite-emitter sampling adapters |
| `coflo.transport` | Boundary atoms, moment encoding and decoding, dielectric flux propagation and energy accounting |
| `coflo.rendering` | Dielectric camera continuation, comparison path tracing and film accumulation |

`coflo.transport.dielectric.propagate_atoms` transfers source-side flux through a dielectric domain and delivers outgoing batches to a receiver callback. `coflo.rendering.dielectric.smooth_chain` evaluates the smooth camera-side chain. `coflo.rendering.path_tracer.trace_paths` is the learned-material comparison path tracer. Scene-level exchange of incident and outgoing state across heterogeneous domains remains a research target.

## Experiments and verification

`experiments/` contains scene adapters, training drivers, benchmarks and the frozen reproduction source. `evaluation/` contains review artifacts, and `docs/worklogs/` records the protocols and results. New reusable transport code belongs in `coflo/`. The root package imports independently of experiment scripts and has no dependency on their assets or checkpoints.

Run the package regression checks from the repository root with the existing Windows environment.

```powershell
& .\external\8dna26\.venv-cu128\Scripts\python.exe -m unittest discover -s tests -v
```

For installation into an existing environment, use `python -m pip install -e .`. The Torch modules support caller-selected devices. The optional Mitsuba backend uses the versions declared in `pyproject.toml`. Set the Mitsuba variant before importing Mitsuba-specific modules.

```python
import mitsuba as mi

mi.set_variant("cuda_ad_rgb")
from coflo.rendering.film import render_frame
```
