# P2 external benchmark candidate inventory (read-only web research, 2026-11-30)

Produced by a research subagent of the non-numbered external-dataset acquisition batch and reviewed by the main session before inclusion. Nothing listed here was downloaded or acquired. Labels: AUTH = stated by an official source; UNVERIFIED = plausible but not authenticated; not found. Treat every UNVERIFIED entry as a lead, not a dataset contract.


Read-only web research, 2026-11-30. No scene assets were downloaded. Paper PDFs were fetched only for text extraction, and three small text/JSON metadata files were read (RTXGI-Assets `LivingRoom/living_room.gltf` and scene JSON files, DNR `animation.json`).

How to read the "Verification" column:
- **AUTH**: the scene name and source are stated in the paper, the official project page or the official repo.
- **UNVERIFIED**: a plausible public version exists, but no official source states that it is the exact file the paper used.
- **not found**: no public source was located.

The GitHub API was used unauthenticated. The Inria GitLab API was used for the Diolatzis repository.

---

## 1. Neural Radiance Caching (NRC)

- **Paper:** "Real-time Neural Radiance Caching for Path Tracing", Thomas Müller, Fabrice Rousselle, Jan Novák and Alexander Keller. ACM TOG 40(4), article 36, SIGGRAPH 2021.
- **URLs:** https://arxiv.org/abs/2106.12372 and https://research.nvidia.com/publication/2021-06_real-time-neural-radiance-caching-path-tracing
- **Scenes:** from the paper text (Fig. 1, Tables 1 and 2, DDGI comparison): **Zero Day** (animated, "© beeple"), **Attic**, **Bistro** and **Living Room**. The paper says the scenes were modelled with the Frostbite BSDF and rendered in Falcor.
- **Credits:** the acknowledgements contain no scene credits. Only Zero Day carries a credit, in Fig. 1.

| Scene | Public source | Format | Animated sequence released? | License | Verification |
|---|---|---|---|---|---|
| Zero Day (Beeple) | NVIDIA ORCA: https://developer.nvidia.com/orca/beeple-zero-day | FBX + DDS (+ Falcor scene file, per the ORCA index) | Paper uses "the Zero Day animation". The ORCA page does not say whether the package contains the animation. **UNVERIFIED** | CC BY 4.0 (ORCA page) | Scene identity matches (same artist and name). Whether it is the exact version used is UNVERIFIED |
| Bistro | NVIDIA ORCA "Amazon Lumberyard Bistro": https://developer.nvidia.com/orca/amazon-lumberyard-bistro. Also as glTF in https://github.com/NVIDIA-RTX/RTXGI-Assets/tree/main/Bistro (FBX2glTF conversion) | FBX + Falcor scene (ORCA); glTF (RTXGI-Assets) | No animation stated | CC BY 4.0 (ORCA page) | The paper does not specify which variant (exterior or interior). UNVERIFIED |
| Attic | NVIDIA USD "Attic" sample (originally https://developer.nvidia.com/usd). The current Omniverse "Sample Scenes Asset Pack" lists "Old Attic" (26 GB zip): https://docs.omniverse.nvidia.com/usd/latest/usd_content_samples/downloadable_packs.html | USD | Not stated | Omniverse page: "free for you to use within your own projects", with no named license. A third-party repo (astrofra/NVIDIA-USD-Attic-Sample) claims CC BY 4.0. **Unresolved** | The paper gives no source. The identification as NVIDIA's Attic USD sample is **UNVERIFIED** (it is inferred from the scene name and the paper's "tarp" description) |
| Living Room | not found as an NRC-paper-specific release. Candidate files exist (see the SDK table) | – | – | – | **UNVERIFIED**. The paper gives no source |

**NRC SDK sample scenes (RTXGI v2.0; NRC library)**

- RTXGI repo: https://github.com/NVIDIA-RTX/RTXGI. Its SDK license is the "NVIDIA RTX SDKs LICENSE" (GitHub: NOASSERTION).
- NRC library: https://github.com/NVIDIA-RTX/NRC (binary library; NOASSERTION). The old NVIDIAGameWorks/Neural-Radiance-Cache URL redirects here.
- RTXGI pulls in the assets repo as the `Assets/Media` submodule: https://github.com/NVIDIA-RTX/RTXGI-Assets. That repo has no repo-level license; its last commits are dated 2025-01 and 2026-02.

| Asset (RTXGI-Assets) | Format | Animated? | License | Notes |
|---|---|---|---|---|
| Bathroom (`LAZIENKA.gltf/.glb`) | glTF | No | CC BY 3.0, "Bathroom" by cenobi (BlendSwap 52486), per the `BLENDSWAP_LICENSE.txt` in the folder | AUTH (license file in the repo) |
| Bistro (`bistro.gltf`) | glTF (FBX2glTF; KHR_materials_pbrSpecularGlossiness, MSFT_texture_dds) | No; the scene JSON adds a directional sun | No license file in the folder. Upstream ORCA Bistro is CC BY 4.0 | Derived from ORCA (inferred from the generator string and the name) |
| CornellBox (`cornell_box.gltf`) | glTF | No | **unresolved** | – |
| LivingRoom (`living_room.gltf`) | glTF (Blender glTF I/O 1.5.17) | **Yes.** `LivingRoom.scene.json` instances the Khronos **BrainStem** skinned/animated glTF ("DancingRobot2") | Room: **unresolved** (no license file). The BrainStem license comes from the Khronos glTF-Sample-Models README (not checked here) | Origin of the room mesh UNVERIFIED. Nothing shows it is the NRC paper's Living Room |
| Sponza (CryEngine/Crytek, PBR textures by A. Pestana) | glTF | No | **unresolved** (the README lists sources only) | `SponzaPlus.scene.json` |
| GltfSampleModels | glTF | Some (e.g. BrainStem) | Per model (Khronos) | Submodule/copy of the Khronos sample models |

A related asset set is **RTXPT-Assets**: https://github.com/NVIDIA-RTX/RTXPT-Assets. Its `ArtLicenses.txt` gives:
- Kitchen: Jay-Artist, BlendSwap 5156, CC BY.
- Living room: Jay-Artist, via casual-effects.com/data, CC BY 3.0.

The repo also contains `living-room.scene.json`. Nothing links it to the NRC paper (UNVERIFIED).

---

## 2. Neural path guiding

### 2a. Neural Parametric Mixtures for Path Guiding (NPM)

- **Authors and venue:** Honghao Dong, Guoping Wang and Sheng Li (Peking University). SIGGRAPH 2023 Conference Papers, DOI 10.1145/3588432.3591533; also arXiv 2504.04315.
- **Project page:** https://neuropara.github.io
- **Code:** https://github.com/neuropara/neural-mixture-guiding, which redirects to `cuteday/neural-mixture-guiding`. No license was detected by the GitHub API. The renderer is the authors' OptiX wavefront path tracer with tiny-cuda-nn.
- **Scene download (official, from the project page):** OneDrive https://1drv.ms/u/s!Aszox9IN38XVktUG4x-57dZYaRNGEg?e=uASFuC. Its contents and format are **UNVERIFIED** (not opened).
- **In the repo:** scene configs `common/configs/scenes/{bathroom,veach-ajar,veach-bidir}.json`. The README says Veach-Ajar, Bathroom and Veach-Egg example scenes are bundled.
- **Scenes:** 10, from Table 2 of the paper: Bathroom, Bedroom, Breakfast Room, Living Room, Pink Room, Salle de Bain, Staircase, Veach Door, Veach Egg, White Room.
- **Credits (paper):** "Mareck (Bathroom), SlykDrako (Bedroom), Wig42 (Breakfast Room, Living Room, Pink Room, Staircase), nacimus (Salle de Bain), Jaakko Lehtinen (Veach Door), Jay-Artist (White Room)", plus scene-format conversion by Benedikt Bitterli.

Bitterli Rendering Resources base URL: https://benedikt-bitterli.me/resources/ (files at `/resources/{mitsuba,tungsten,pbrt-v4}/<file>.zip`).

| Scene | Probable public source | Format | Animated? | License (Bitterli page) | Verification |
|---|---|---|---|---|---|
| Bathroom (Mareck) | Bitterli `bathroom.zip` "Contemporary Bathroom" | Mitsuba 3 / Tungsten / pbrt-v4 | No | CC0 1.0 | Creator matches; exact file UNVERIFIED |
| Bedroom (SlykDrako) | Bitterli `bedroom.zip` | same | No | CC0 1.0 | Creator matches; UNVERIFIED |
| Breakfast Room (Wig42) | Bitterli `dining-room.zip` "The Breakfast Room" | same | No | CC BY 3.0 | Creator matches; UNVERIFIED |
| Living Room (Wig42) | Bitterli `living-room.zip` ("Grey & White Room") **or** `living-room-3.zip` ("Modern Living Room"); both are by Wig42 | same | No | CC BY 3.0 | **Ambiguous** which one |
| Pink Room (Wig42) | **not found** on the current Bitterli page | – | – | unresolved | UNVERIFIED (possibly only in the OneDrive bundle) |
| Salle de Bain (nacimus) | Bitterli `bathroom2.zip` | same | No | CC BY 3.0 | Creator matches; UNVERIFIED |
| Staircase (Wig42) | Bitterli `staircase.zip` "The Wooden Staircase" | same | No | CC BY 3.0 | Creator matches; UNVERIFIED |
| Veach Door (credited J. Lehtinen) | Bitterli `veach-ajar.zip` (listed with Bitterli as creator); a config is also in the repo | same | No | CC0 1.0 | UNVERIFIED (credit mismatch: Lehtinen vs Bitterli) |
| Veach Egg | Bundled in the repo (per README); **not** on the Bitterli page | – | No | unresolved | – |
| White Room (Jay-Artist) | Bitterli `living-room-2.zip` "The White Room" | same | No | CC BY 3.0 | Creator matches; UNVERIFIED |

### 2b. Online Neural Path Guiding with Normalized Anisotropic Spherical Gaussians (NASG)

- **Authors and venue:** Jiawei Huang, Akito Iizuka, Hajime Tanaka, Taku Komura and Yoshifumi Kitamura. ACM TOG 2024, DOI 10.1145/3649310; arXiv 2303.08064.
- **Code:** the paper says it is "given in the supplemental material". **No public repository found.**
- **Scenes:**
  - GPU experiments (in-house renderer "Clight"): Ajar, Bathroom, Bidir, Box, Corridor, Kitchen, Glossy Tube, Pool.
  - Mitsuba experiments: Ajar, Bathroom, Wine, Bidir, Kitchen, Maze, Box, Staircase, Torus.
  - "Ring" is also mentioned.
- **Credits:** the paper contains no scene credits (the acknowledgement is funding only).

| Scene | Probable public source | Animated? | License | Verification |
|---|---|---|---|---|
| Ajar, Bidir | Bitterli `veach-ajar.zip`, `veach-bidir.zip` | No | CC0 1.0 | UNVERIFIED (inferred from the names) |
| Bathroom | Bitterli `bathroom.zip` or `bathroom2.zip` | No | CC0 / CC BY 3.0 | UNVERIFIED, ambiguous |
| Kitchen | Bitterli `kitchen.zip` (Jay-Artist) | No | CC BY 3.0 | UNVERIFIED |
| Staircase | Bitterli `staircase.zip` or `staircase2.zip` | No | CC BY 3.0 | UNVERIFIED, ambiguous |
| Box, Corridor, Glossy Tube, Pool, Wine, Maze, Torus, Ring | not found | – | unresolved | not found |

---

## 3. "NeLP": not resolved

No paper titled "Neural Light Path" or using the acronym "NeLP" was found in web searches. Candidates, none confirmed to be the intended one:

| Candidate | Venue | URL | Code / scenes |
|---|---|---|---|
| **NeLT: Object-Oriented Neural Light Transfer**, C. Zheng, Y. Huo et al. (ZJU) | ACM TOG 42(5), article 163, 2023, DOI 10.1145/3596491 | https://dblp.org/rec/journals/tog/ZhengHMZWHWB23 | No official code/scene repo found. DNR (SIGGRAPH Asia 2024) says it used "the pre-trained model and the rendering framework provided by the authors" and reproduced a "Nelt-Box" scene, so some private sharing existed. This is the closest match by name; ReST-GI docs already cite NeLT |
| Efficient Light Probes for Real-time Global Illumination (Guo et al.) | ACM TOG 2022 | – | Not checked |
| Neural Irradiance Volume (Coomans et al., 2026 preprint) | arXiv 2602.12949 | https://arxiv.org/abs/2602.12949 | Not checked |

All three are UNVERIFIED as the intended "NeLP".

---

## 4. 8DNA

- **Paper:** "8DNA: 8D Neural Asset Light Transport by Distribution Learning", Liwen Wu, Haolin Lu, Bing Xu, Miloš Hašan and Ravi Ramamoorthi. arXiv 2604.25129, submitted 2026-04-28. The repo README says SIGGRAPH 2026; arXiv lists no venue.
- **Code:** https://github.com/lwwu2/8dna26. No license detected by the GitHub API. Renderer: Mitsuba 3 with a custom integrator.
- **Official asset downloads (repo README):**
  - Assets: https://drive.google.com/file/d/1qzjHv7-5sBBcVc5fQhAJQyXoZpG3M8Cg/view
  - Pretrained weights: https://drive.google.com/file/d/1WeYpquFoDTZzbwpHotiwIRwKdBskULcY/view
  - Contents not opened. Each asset is placed in `scenes/<asset-name>`.
- **Assets in the paper:** Candle, Milk, Cat, Seal, Dragon, Bunny, CurlHair, Hair, Fabric, Teaset, Cube (NeuralSSS comparison), Cloud. Appendix C has a Bunny + Dragon + Cat composition, and the credits also mention Flowers and Lego.
- **Dynamic sequence:** none. All results are static configurations.
- **Credits (Appendix B, sources only; no artists or licenses given):**
  - Candle, Seal, Teaset: Sketchfab.
  - Cat and the table textures: Poly Haven.
  - CurlHair: Bitterli (2016).
  - Hair: Blender Demo.
  - Cloud: Kallweit et al. 2017.
  - Flowers: Mullia et al. 2024.
  - Lego, the environment map and Cat's albedo volume: Mitsuba 3 gallery.

| Asset | Public source | Format | Animated? | License | Verification |
|---|---|---|---|---|---|
| All paper assets | Official Google Drive bundle (above) | Mitsuba 3 scene folders (inferred from the repo layout; not opened) | No | **unresolved** (no license for code or bundle; Sketchfab items carry per-model licenses not stated) | AUTH that the bundle is the paper's assets (README: "Assets presented in the paper"); contents UNVERIFIED |
| CurlHair | Bitterli `curly-hair.zip` (Cem Yuksel) or `hair-curl.zip` (Bitterli) | Mitsuba / Tungsten / pbrt-v4 | No | CC BY-NC 3.0 (curly-hair) or CC0 (hair-curl) | Ambiguous |
| Cloud | Kallweit et al. 2017 (Disney cloud dataset); URL not checked | VDB | No | not checked | UNVERIFIED |

---

## 5. LightFormer

- **Paper:** "LightFormer: Light-Oriented Global Neural Rendering in Dynamic Scene", Haocheng Ren, Yuchi Huo, Yifan Peng, Hongtao Sheng, Weidong Xue, Hongxiang Huang, Jingzhen Lan, Rui Wang and Hujun Bao. ACM TOG 43(4), SIGGRAPH 2024, DOI 10.1145/3658229.
- **Project page:** https://wylighting.github.io/lightformer (paper, supplementary, video, interactive viewer). **No code and no data/scene links.**
- **Scenes:** four "highly dynamic scenes" built by the authors, all rendered in Falcor: **Chess**, **Gig**, **Emernald Square** (sic) and **Living Room**. A Chess-Luminaire variant uses a complex luminaire after Zhu et al. 2021.
  - Chess: chessboard and animated specular chessmen in a Cornell box.
  - Gig: stage with 7 lights and 28 animated characters.
  - Emerald Square: 10.68 M triangles, 40 animated characters and buses, environment light.
  - Living Room: 2 animated characters, 3 area lights, movable sofa and lights.
- **Training data:** 20,000 random training and 100 test configurations per scene, 512² at 2048 spp. Acknowledgements: "He Zhu for preparing 3D scenes".

| Scene | Public source | Animated sequence released? | License | Verification |
|---|---|---|---|---|
| Chess, Gig, Living Room (animated versions) | **not found** | No | – | not found |
| Emerald Square, base asset | NVIDIA ORCA "NVIDIA Emerald Square": https://developer.nvidia.com/orca/nvidia-emerald-square | The authors' animated version (characters, buses) is not released | ORCA page license not read (**unresolved**) | Base identity inferred from the name; UNVERIFIED |

---

## 6. Active Exploration for Neural Global Illumination of Variable Scenes

- **Paper:** Stavros Diolatzis, Julien Philip and George Drettakis. ACM TOG 41(5), 2022, DOI 10.1145/3522735; arXiv 2203.08272.
- **Project page:** https://repo-sam.inria.fr/fungraph/active-exploration/
- **Code:**
  - https://gitlab.inria.fr/fungraph/active-exploration (public; last activity 2022-08). Contents: `scenes/`, `models/` (pretrained), `data_generation/`, a custom Mitsuba 2 with variable-scene XML.
  - The GitHub mirror https://github.com/diolatzis/active-exploration contains only a README.
- **License:** custom Inria research `LICENSE.md` ("Inria hold all the ownership rights on the Software"; research use/test/evaluate).
- **Paper text:** "several modified scenes from the Bitterli dataset"; the README says "variations of some of the scenes from Bitterli's repository".
- **Scenes (7):**
  - Bathroom (shower door added, 8D)
  - Living Room (window blinds added, 7D)
  - Bedroom (sun direction, 6D)
  - Veach Door (opening door, 6D)
  - Sphere Caustic (modified Cornell box, 11D)
  - Spaceship (3 emitters, 8D)
  - Veach Egg (egg and spotlight, 9D)

  The CNSR "ArchViz" scene was recreated for one comparison.

| Scene (repo folder) | Public source | Format | Variable / dynamic definition released? | License | Verification |
|---|---|---|---|---|---|
| bathroom, bedroom, living-room, spaceship, sphere-caustic, veach-ajar, veach-egg | https://gitlab.inria.fr/fungraph/active-exploration/-/tree/master/scenes (each has `scene.xml`, `preview.xml`, `preview_buffers.xml`, plus meshes/textures/models) | Mitsuba 2 XML (custom variable-parameter extension) | **Yes**: parametric variability (not a fixed frame sequence) is encoded in the XML; see `docs/variations.md` | Code: Inria license. Underlying Bitterli assets: bathroom CC0, bedroom CC0, spaceship CC0, veach-ajar CC0; living-room is CC BY 3.0 (Bitterli living rooms). veach-egg and sphere-caustic upstream unresolved | **AUTH** (official repo states these are the paper's scenes). Which Bitterli living room was used is UNVERIFIED |

---

## 7. ReSTIR PT Enhanced

- **Paper:** "ReSTIR PT Enhanced: Algorithmic Advances for Faster and More Robust ReSTIR Path Tracing", Daqi Lin, Markus Kettunen and Chris Wyman (NVIDIA). Proc. ACM CGIT / I3D 2026 (Best Paper per the NVIDIA page). Note: 2026, not 2025.
- **URLs:** https://research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/ (paper and supplementary PDFs, video). **No code or data link** on the page.
- **Implementation context:** Falcor, starting from the original ReSTIR PT source code; RTX 5880 Ada; 1920×1080.
- **Scenes:** none are credited in the acknowledgements.
  - Main paper: Spaceship (Fig. 1), Veach Ajar, Carousel, Opera House, Bathroom (Table 1 timing set), Tower Bridge, Kitchen, Watercolor, Zero Day, Crown.
  - Supplement adds: Burger Restaurant, Bistro Exterior.

| Scene | Probable public source | Animated? | License | Verification |
|---|---|---|---|---|
| Veach Ajar | Bitterli `veach-ajar.zip`; an **animated** Falcor pyscene version ships in the original ReSTIR PT repo https://github.com/DQLin/ReSTIR_PT (BSD-3-Clause; `RunReSTIRPTDemo.bat`, "animated version of the VeachAjar scene ... contained in the repo") | Camera / scene animation in the ReSTIR PT (2022) repo | CC0 (scene); BSD-3 (code) | That this is the Enhanced paper's exact version is UNVERIFIED |
| Zero Day | ORCA (see §1) | UNVERIFIED | CC BY 4.0 | UNVERIFIED |
| Bistro Exterior | ORCA Bistro | No | CC BY 4.0 | UNVERIFIED |
| Kitchen | Bitterli `kitchen.zip` or the RTXPT-Assets kitchen (Jay-Artist) | No | CC BY 3.0 / CC BY | UNVERIFIED, ambiguous |
| Bathroom, Spaceship | Bitterli `bathroom.zip` / `spaceship.zip` | No | CC0 | UNVERIFIED |
| Crown | Possibly Intel "Crown" (Martin Lubich; pbrt-v4 scenes). Not checked | – | unresolved | UNVERIFIED |
| Carousel, Opera House, Tower Bridge, Watercolor, Burger Restaurant | not found | – | – | not found |

Implementation note: NVIDIA RTXDI v3.0 (https://github.com/NVIDIA-RTX/RTXDI) ships ReSTIR PT. Its changelog lists "duplication-map" decorrelation inputs, a technique named in the Enhanced paper. Nothing states that RTXDI is the paper's implementation (UNVERIFIED).

RTXDI-Assets (https://github.com/NVIDIA-RTX/RTXDI-Assets) contains Arcade, BrainStem, CornellBox, bistro, bistro_mirrors, environment maps and IES profiles. Its repo-level license is MIT ("Copyright (c) 2023 NVIDIA GameWorks"). Per-asset upstream licenses were not checked (Bistro upstream is CC BY 4.0).

---

## 8. Other dynamic-GI works with downloadable animated / variable scenes

| Work | Venue | Code / data | Scenes released | Dynamic content released | License | Verification |
|---|---|---|---|---|---|---|
| **Dynamic Neural Radiosity with Multi-grid Decomposition** (Su, Dong, Ren, Jin, Wang, Chen, Li; PKU) | SIGGRAPH Asia 2024 (Conference Papers, art. 23) | https://github.com/woAIxuexiSR/dynamic-neural-radiosity (MIT; last push 2026-11-26; `modern-mitsuba` branch); project https://woaixuexisr.github.io/papers/dynamic-neural-radiosity | Paper: 7D Dining Room, 5D Living Room, 6D Veach Door, 6D Bedroom, a 23-variable scene, a modified Cornell Box, Nelt-Box (comparison), White Room (credited). **Repo `scenes/` contains only `dining-room`** (scene.xml, animation.json, ref.exr, models, textures) | Yes, parametric: `animation.json` interpolates material params and translates / rotates / scales named shapes and the env-map emitter between start and end values | Code MIT. Dining Room upstream = Bitterli `dining-room.zip` (Wig42, CC BY 3.0); the paper credits the scene creators and Bitterli's conversion | AUTH for dining-room. Other paper scenes not found in the repo |
| **ReSTIR PT / GRIS** (Lin et al., SIGGRAPH 2022), the base of §7 | SIGGRAPH 2022 | https://github.com/DQLin/ReSTIR_PT (BSD-3-Clause) | Animated VeachAjar Falcor pyscene in the repo | Yes (animated demo scene) | BSD-3 (code); CC0 (Veach Ajar, Bitterli) | AUTH (README) |
| **RTXGI v2.0 / RTXDI SDK samples** (NVIDIA) | SDK | RTXGI-Assets; RTXDI-Assets (MIT); RTXPT-Assets | Bistro, LivingRoom + BrainStem, Bathroom, Sponza, Cornell (RTXGI); Bistro, Arcade, BrainStem (RTXDI); Kitchen, Living room, others (RTXPT) | Skinned-animated BrainStem glTF only (instanced in the scene JSON). No recorded camera/geometry sequences were verified | Mixed (see §1, §7) | AUTH for the contents. Animation scope beyond BrainStem UNVERIFIED |

Checked and not listed: ReSTIR GI (Ouyang et al. 2021) has no separate scene release (it is implemented in RTXDI). DDGI (Majercik et al. 2019) and the AMD GI-1.0 / Capsaicin scene sets were not verified to include animated sequences.

---

## Source URLs

**Papers and project pages**
- https://arxiv.org/abs/2106.12372 (NRC paper)
- https://arxiv.org/html/2504.04315v1 and https://neuropara.github.io (NPM)
- https://arxiv.org/html/2303.08064v2 (NASG)
- https://arxiv.org/abs/2604.25129 and https://arxiv.org/html/2604.25129v1 (8DNA)
- https://wylighting.github.io/lightformer and https://wylighting.github.io/lightformer/static/pdf/paper.pdf (LightFormer)
- https://arxiv.org/pdf/2203.08272 and https://repo-sam.inria.fr/fungraph/active-exploration/ (Active Exploration)
- https://research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/ (paper and supplemental PDFs; ReSTIR PT Enhanced)
- https://woaixuexisr.github.io/papers/dynamic-neural-radiosity (paper.pdf; DNR)

**Repositories**
- https://github.com/NVIDIA-RTX/RTXGI, https://github.com/NVIDIA-RTX/RTXGI-Assets, https://github.com/NVIDIA-RTX/NRC, https://github.com/NVIDIA-RTX/RTXDI, https://github.com/NVIDIA-RTX/RTXDI-Assets, https://github.com/NVIDIA-RTX/RTXPT-Assets
- https://github.com/cuteday/neural-mixture-guiding
- https://github.com/lwwu2/8dna26
- https://gitlab.inria.fr/fungraph/active-exploration
- https://github.com/DQLin/ReSTIR_PT
- https://github.com/woAIxuexiSR/dynamic-neural-radiosity

**Asset libraries**
- https://developer.nvidia.com/orca, https://developer.nvidia.com/orca/beeple-zero-day, https://developer.nvidia.com/orca/amazon-lumberyard-bistro
- https://docs.omniverse.nvidia.com/usd/latest/usd_content_samples/downloadable_packs.html
- https://github.com/astrofra/NVIDIA-USD-Attic-Sample (third-party claim of CC BY 4.0)
- https://benedikt-bitterli.me/resources/
