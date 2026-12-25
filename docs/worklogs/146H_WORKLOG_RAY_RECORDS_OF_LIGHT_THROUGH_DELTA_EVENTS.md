# WL146H — Ray records of the source's light through delta events

Append-only record. Follow-up of WL146 to WL146G (the first-hit readout in Canonical CoFLO): the light of the source
that comes through glass, mirrors and narrow lobes, which kept the `glass` scene on the second-hit readout.

- Date: 2026-12-25. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`
  (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: owner messages of 2026-12-25. "glass caustic ray-level record부터 이어서 진행해. 그리고 이제 어느 정도
  Frametime이 확보되었다고 판단되면 State Build 비용 절감을 목표로 삼아. Global Factor Reuse랑 연결지어서 봐도
  좋겠다." (go on with the glass caustic as ray-level records; then, once the frame time is judged sufficient, the cost of the
  state build, tied to the reuse of the Global factors). Ray-level records of the caustic were part of the earlier order "3번에 대해,
  모두 진행해".
- Code: canonical (`coflo/`, `coflo_playground/`), on top of `e74cdddf`; the commit that carries this file.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/146H/` (four figures, `index.html`, `index.pdf`, `numbers.json`, `summary.json`, `manifest.json`);
  every number below is read from `numbers.json` or from the logs in
  `results/coflo145/first_hit_dev/ray_level_chain_records/` (not tracked) that the text names.

## 1. What was missing

The first-hit camera follows its path through a delta event: glass, an ideal mirror, a lobe narrower than one direction
bin of the carrier. The light of a source takes the same events on its way to a surface. That light (the caustic under a
glass sphere, the light a mirror throws on a wall) was part of the outgoing state, and an outgoing state holds it at the
resolution of the carrier's lattices. In `glass` the caustic was a blurred spot (crop around it: rms 32.9 % of the image
mean), so the scene kept the second-hit readout with a camera pass written for one glass sphere (`glass_camera.py`).
The same blur was in `near` (the light its near-mirror panel throws on the right wall) and in the mirror and glass
fixtures of WL146 as senders.

## 2. Who owns which path

The surfaces at which the first-hit camera continues a path are the **chain surfaces** D: dielectric boundaries and
surfaces whose lobe is narrower than one direction bin, ideal mirrors among them
(`coflo.transport.delta_chains.chain_surfaces`; one set for the camera and for the records). n counts the scattering events
off D.

| order | light at the read point y | owner |
|---|---|---|
| n = 1 | straight from the source: next-event estimate at y | camera (LOW) |
| n = 1 | from the source through one or more events on D: ray records | camera (LOW); was part of the state |
| n >= 2 | everything else | Single-flight and Global states |

The states follow from that (`coflo.transport.compose.coflo_total(chains=)`):

```
q = S s          without the source's incidence on D
G = S (E1 + c + E)      c: the arrivals of the chains, projected on the incident lattice
R = S (E1 + C G)        c is not added here: the camera has it
```

On the boundary of a medium, where every order is read from the state, c is added in the last line as well. The learned E
already holds every sequence of events of the orders it was trained for (n >= 3 of the counting that includes D), so beside
a generator c holds the chains of one event and the camera's records those of at most two (`GLOBAL_CHAIN = 2`); three and
more come out of E. Without a generator (`explicit_total`) a chain of any length counts as one order. This keeps the
structure: the relation, the Single-flight state and the learned Global state are used as before, and nothing in the
rule names glass or a shape.

`tests/test_coflo_delta_chains.py` checks the ownership against a path tracer in a closed room with a mirror block, a mirror
floor and a glass ball: image mean within 1 %, worst 8 x 8 block within 2.5 %.

## 3. The records (`coflo/transport/delta_chains.py`, `coflo/physical/carrier_points.py`)

- *Tracing.* 2^22 start points on the patches of D, nine tenths in proportion to the flux a patch receives (a pilot of 64
  points a patch) and one tenth by area; low-discrepancy numbers per patch; the light at a start point is the camera's
  next-event estimate (`direct_light`: area emitters, spots, environment). The scene's own response carries the flux
  on, the boundary of a dielectric object on both sides, in one recorded loop until the first surface off D.
- *Maps.* The arrivals of a patch are summed on hat functions of a grid of up to 128 x 128 cells; coarser grids follow
  exactly by restriction. The detail of a finer grid is kept in proportion to how far it stands out of its sampling noise
  (weight 1 - (1.5 sigma)^2 / detail^2, 0 below), so a sharp caustic stays sharp and faint light is smooth. Every cell keeps four
  directions of arrival, drawn by flux.
- *Reading.* Inside the camera's kernel: irradiance bilinearly at the address of the read point, one of the cell's
  directions, the physical response at the point.
- *Projection.* A thinned set of at most 2^20 arrivals stays on the device (37 to 44 MB) and is projected on the incident
  lattice for c.
- They belong to one set of poses and are traced again after every edit.

Against an independent light tracing (48 x 2^24 packets, only D scatters; `flux_*.json`, eight seeds):

| scene | D | arrivals of 4,194,304 starts | total flux | per surface | irradiance maps: relative L2 / mean ratio | trace (ms) |
|---|---|---|---|---|---|---|
| `glass` | sphere, 32 patches | 3,672,013 | 1.0000 | 0.9995 to 1.0058 | 1.9 % / 1.0013 | 37 (first 297) |
| `near` | panel and sphere, 102 patches | 3,443,400 | 1.0004 | 0.9923 to 1.0028 | 9.4 % / 0.9919 | 65 (first 432) |
| `area` | floor, 144 patches | 3,139,498 | 0.9998 | 0.9973 to 1.0004 | 4.0 % / 0.9987 | 46 (first 293) |

The relative L2 includes the noise of the light tracing itself.

## 4. Order of the composition and memory

`near` (1,306 patches, 1,698 rows of the read state) filled the card with the records in place: after camera frames the
second build took 22.4 s, 19.6 s of it in the coupling (`state_coupling`), because Windows moved GPU memory out. Two causes in the
canonical code, both changed without changing the result:

- `coflo_total` held up to three states beside the one it was forming. It now takes the steps in the order E, q,
  E1 + E, q + G, C (q + G) = E1 + C G, R, each added to the state that is there: beside s one incident and one outgoing
  state.
- `LinkCoupling.radiance` and `_deposit` copied the whole outgoing state and all entries of the relation for
  the coarse cell tables. They now work in groups of 64 patches and in chunks of entries: the temporaries of the coupling fall
  from 3.39 to 1.07 GB in `near`, one application from 210 to 164 ms (`glass` 102 to 78-90 ms, `cushion` 25 to 25 ms). The
  incident states of both versions differ by 1.2e-8 to 3.4e-8 (relative L1).

The records are traced before the backend's memory plan. `near` now builds in 2.6 to 2.8 s; the card is used up to 15.4 of
15.9 GB. With the traced coupling (no default of any Playground scene any more) q and G now share the packets of the second
coupling.

## 5. Images

256 x 256, 64 camera samples (four cameras of 16 with one sample sequence), draft state, seed 100. rms / mean of the
difference, mean over RGB, in % of the reference's image mean (figure 01).

| scene | WL146F | light through D in the state | ray records | reference |
|---|---|---|---|---|
| `glass` | 14.48 / -0.39 | 16.18 / +0.47 | 13.44 / +0.43 | Mitsuba, 16,384 samples |
| `glass`, off the lamp and the sphere | 5.44 / -0.36 | 9.14 / +0.51 | 1.70 / +0.46 | |
| `near` | 3.53 / -1.38 | the same | 2.78 / -1.37 | below |
| `area` | 8.78 / +0.16 | the same | 8.76 / +0.08 | Mitsuba, 65,536 samples |
| `sss` | 2.56 / -1.96 | no such light | 2.56 / -1.96 | fixture's path tracer, six interactions, 4,096 samples |
| `cushion` | 1.23 / -0.70 | no such light | 1.23 / -0.70 | Mitsuba, eight interactions, 32,768 samples |

- `glass`: 0.9 % of the pixels show the lamp or the sphere and hold 98 % of the squared error that is left (the edge of the
  lamp, the reflections in the sphere at 64 samples). The crop around the caustic (figure 02): 32.9 % in the state, 19.6 %
  with the second-hit readout of WL146F, 4.8 % with ray records.
- `near`, *the reference*. In the former one (4,096 samples of the fixture's path tracer) the light through the
  near-mirror panel sits in isolated bright pixels; WL146F therefore did not judge the right wall.
  The new reference is a path tracer of the same six interactions with 8,192 samples that takes this light from ray
  records *without* smoothing, a new set of 2^22 starts for every 64 samples (`parts_reference.py`, `RECORDS=1`). It
  shares the tracing of section 3 with the image under test, which section 3 checks independently. Against the
  former reference the frame's rms is 64.1 % before and 64.0 % now, all of it that noise.
- On the right wall of `near` (figure 03) rms falls from 7.09 to 3.30 % of the image mean.

By owner of the light (rms / mean; `glass` off the lamp and the sphere):

| | camera's part | state's part |
|---|---|---|
| `glass`, light through D in the state | 0.31 / -0.00 | 9.12 / +0.50 |
| `glass`, ray records | 0.49 / -0.00 | 1.65 / +0.46 |
| `near`, WL146F | 1.34 / +0.02 | 3.16 / -1.40 |
| `near`, ray records | 1.37 / +0.00 | 2.25 / -1.37 |

Two builds with different seeds differ by 0.92 (`glass`), 0.08 (`near`), 0.01 (`area`), 0.22 (`sss`) and 0.05 %
(`cushion`) of the image mean. In `glass` that is the sampled response of the sphere.

## 6. Mirror, glass and glossy surfaces as senders

The fixture room of WL146 at rest, 288 patches, explicit orders up to 12, no learned part, 256 camera samples
(`experiments/coflo145/chain_senders.py`, figure 04). The reference is the mean of two path-traced halves.

| sender | rms, in the state | rms, ray records | without the reference's noise | mean |
|---|---|---|---|---|
| mirror floor | 4.19 % | 3.65 % | 2.43 -> 1.29 % | -0.99 -> -0.99 % |
| mirror cube | 5.96 % | 2.20 % | 5.82 -> 1.79 % | -1.77 -> -1.06 % |
| glass sphere | 24.05 % | 5.39 % | 23.87 -> 4.54 % | +0.26 -> -0.80 % |
| glossy floor, GGX 0.05 | 3.00 % | 2.52 % | 1.96 -> 1.10 % | -0.45 -> -0.67 % |

## 7. Times

Playground backend, 16 samples a pixel, median of six frames after the kernels are compiled; three builds in a row
(`frames_*.log`). No edit lies between these builds: an edit also updates the relation and traces the records.

| scene | camera + read (ms) | build: first / second / third (s) |
|---|---|---|
| `glass` | 9 + 6 = 16 | 2.67 / 1.66 / 1.74 |
| `near` | 21 + 9 = 29 | 4.55 / 2.68 / 2.73 |
| `area` | 10 + 6 = 16 | 1.72 / 0.77 / 0.76 |
| `sss` | 10 + 11 = 22 | 6.72 / 5.44 / 5.44 |
| `cushion` | 6 + 32 = 38 | 1.62 / 0.81 / 0.81 |

The camera pass through the glass is a change of its own (events on a dielectric boundary as steps of the recorded loop);
it is in the same commit and recorded in WL147A.

## 8. What changed in the Playground

`glass` uses the first-hit readout and the link coupling like the other four scenes. Its sphere takes and gives light on
the lattices of its boundary in the state; the records and the camera pass know no shape. `glass_camera.py` stays for
`--readout second`.

## 9. What is left to see

- `glass`: light of two bounces through the sphere is part of the state. The bright spot the lamp makes on the ceiling
  has a caustic of its own beside the lamp's; the lattice on the sphere's boundary blurs it (the blue spot next to
  the caustic in figure 02). Faint streaks on the back wall come from the sampled response of the sphere.
- `area`: the grain of the lamp's reflection on the glossy floor, as before.
- `near`: the state's part is 1.4 % too dark in the mean, as before.
- Fixture rooms: a dark line one or two pixels wide at the foot of the cube on a mirror or glossy floor; a dark spot
  in front of the cube in the room with the glass sphere, about 5 % of the image mean; the lamp's reflections in the glass
  sphere are grainy at 256 samples.

## 10. Tests

All 36 files `tests/test_coflo_*.py`, each in a process of its own with the code of this commit: all pass.
New: `tests/test_coflo_delta_chains.py` (9: chain surfaces are those the camera continues at; points on the charts; flux and
map against light tracing; records of other poses and too long chains are refused; the walk through glass in the loop
against the stepwise walk; mesh receivers; ownership with a mirror block, a mirror floor and a glass ball). The ownership tests use
bounds of 1 % (mean) and 2.5 % (worst block), set after a measurement of the margins, which the comments state.
`test_coflo_first_hit_renderer` asks for `chains is None` in a scene without delta events.

## 11. Limits and open items

- The records are traced again as a whole after every edit, also after one that moves nothing on the paths of a chain.
- A chain of more than two events beside a generator belongs to the learned state, so its light keeps the resolution of the
  lattice (a mirror seen in a mirror seen in a mirror, as a sender).
- The generator of `glass` is still set to zero on the sphere's boundary (WL130A trained it without that target).
- `SceneState.image` and `coflo_response` take no records: there this light stays in the state.
- The relation's blockers do not include the emitters of `area` and of the glass room.
- `near` stays close to the memory of the card.
- The Playground was not opened in a browser for these measurements, and no build after an edit is timed here.
