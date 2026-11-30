# Datasets: categories, policy and storage

This page is the entry point for scene and dataset records in ReST-GI.

## Three categories

They are kept in separate registries. A scene belongs to one category per version.

| Category | Purpose | Registry |
|---|---|---|
| **1. External Benchmarks** | Original scenes and evaluation sequences of other publications, for comparison with existing methods, complex-scene applicability, scalability and final evaluation | [EXTERNAL_BENCHMARK_REGISTRY.md](EXTERNAL_BENCHMARK_REGISTRY.md) |
| **2. ReST-GI Contribution-oriented Datasets** | Scenes and dynamic sequences designed by ReST-GI for its own contribution claims | not yet created (nothing registered) |
| **3. Controlled Research / Stress Tests** | Mechanism-level fixtures and stress scenes of the research batches (e.g. WL53–WL116 fixtures, SSS near-contact sequences, LR3 learned-transport datasets) | recorded in each batch's protocol and Worklog; no central registry yet |

## Policy

> **External benchmarks preserve original scenes and evaluation sequences. Newly designed research-specific dynamic sequences belong exclusively to ReST-GI's contribution-oriented datasets.**

For external benchmarks this means:
- **Keep the originals.** Geometry, transforms, materials, textures, lighting, cameras, animation sequences, scale and coordinate conventions, and evaluation configurations stay as published.
- **Keep the publication's own form.** A publication that provides only a static scene keeps a static scene. No motion is added.
- **Convert only when needed.** Format conversion is allowed only for acquisition validation or faithful inspection. Converted files go under `derived/`, never over the originals. A conversion is not physical equivalence.
- **Acquisition is not qualification.** Acquired files do not make an experimentally qualified benchmark. Adapter work and physical qualification are separate, owner-authorised batches.
- **Version identity.** A scene version is identified by its source and hash. Do not merge two versions, even if they look alike, without a file-level equivalence check.

## Storage

- **Original assets** (large binaries): `C:/Users/dna10/ReST-GI-Datasets/external/`. Layout:
  - `original/<id>/archive` and `original/<id>/extracted`: an archive and its contents.
  - `original/<id>/repo`: a pinned git checkout made with `core.autocrlf=false`.
  - `derived/<id>`: converted files.
  - `inspection/<id>`: inspection and preview outputs.
- **In the repository:**
  - `datasets/external_benchmarks/`: acquisition and inspection scripts, `sources.json`, the per-dataset manifests (per-file size and SHA-256), `inspection*.json`.
  - [EXTERNAL_BENCHMARK_REGISTRY.md](EXTERNAL_BENCHMARK_REGISTRY.md): the human registry.
  - Large binaries are not committed.
- **Pre-existing stores (registered, not moved):**
  - `C:/Users/dna10/TransGI-Reproduction-data/` (TransGI reproduction scenes, including LR3 and its references).
  - The working clones under `C:/Projects/`.
