# CoFLO

CoFLO develops composable functional light transport. The transport contract defines how intrinsic material response, geometry-dependent coupling and camera readout interact. [Current architecture](docs/Architecture.md)

## Framework source

| Package | Responsibility |
| --- | --- |
| `coflo.geometry` | Object-local convex domains, rigid transforms, boundary ports and room intersections |
| `coflo.materials` | Dielectric, surface and medium response kernels and descriptor conditioning |
| `coflo.physical` | Scene adapters and ray tracing, and the kernels of a state build: recorded in Dr.Jit where the scene's materials are sampled along rays, CUDA C++ elsewhere (`coflo.physical.cuda_kernel`; the `*.cu` files stand beside the modules that use them) |
| `coflo.lighting` | Spherical-emitter FIX and Lambert-room BOUNCE source state |
| `coflo.transport` | Boundary atoms, moment encoding and decoding, dielectric flux propagation, receiver maps and energy accounting |
| `coflo.rendering` | Independent optical-room camera readout, plus comparison path tracing and film accumulation |

- `coflo.transport.optical_room.solve_optical_room` constructs camera-independent FIX or BOUNCE receiver state in the open-front optical room. `coflo.transport.dielectric.propagate_atoms` streams outgoing boundary atoms to an exterior-coupling callback.
- `coflo.rendering.optical_room.read_room` and `read_through_dielectric` evaluate the constructed receiver fields for a camera configuration. The through-dielectric readout uses the smooth local optical continuation.
- `coflo.materials.dielectric.load_boundary_net` loads a WL130 state dict. `coflo.materials.boundary_training.train_boundary` fits the same network from local interface targets.

Scene-level exchange of incident and outgoing state across heterogeneous domains remains a research target. The Mitsuba comparison renderer is an optional evaluation path.

## Experiments and verification

`experiments/` contains scene adapters, training drivers, benchmarks and the frozen reproduction source. `evaluation/` contains review artifacts, and `docs/worklogs/` records the protocols and results. New reusable transport code belongs in `coflo/`. The root package imports independently of experiment scripts and has no dependency on their assets or checkpoints.

Run the package regression checks from the repository root with the existing Windows environment.

```powershell
& .\external\8dna26\.venv-cu128\Scripts\python.exe -m unittest discover -s tests -v
```

For installation into an existing environment, use `python -m pip install -e .`. The Torch modules support caller-selected devices. The optional Mitsuba backend uses the versions declared in `pyproject.toml`. Set the Mitsuba variant before importing Mitsuba-specific modules. The CUDA C++ kernels are compiled at first use by the compiler that comes with Torch and kept in `%LOCALAPPDATA%\coflo\kernels` (Linux: `~/.cache/coflo/kernels`), or in the folder that `COFLO_KERNELS` names.

```python
import mitsuba as mi

mi.set_variant("cuda_ad_rgb")
from coflo.rendering.film import render_frame
```
