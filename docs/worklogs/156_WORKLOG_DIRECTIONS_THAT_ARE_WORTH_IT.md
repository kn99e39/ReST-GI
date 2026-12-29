# WL156 — The directions that are worth it

Append-only record. A new number, since a rule takes the place of the economy `small` of WL150B; the number is provisional, the owner classifies.

- Date: 2026-12-29, 16:10 to 17:42. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-29: "휴리스틱 없도록 구현해서 small 휴리스틱은 대체할 수 있도록 구현해줘." The rule that was handed over by the session "Projects 폴더 접근 권한" (`results/state_numbers/HANDOVER_WL132.md`, section 2) is the starting point; section 3 says what became of it.
- **What kind of progress this is:** Runtime Optimization, by a smaller state. The selective update of the learned Global factors is not touched.
- Code: canonical (`coflo/`), branch `wl156_fixed_cost`, measured commit `fdac5b8b`. Options in all measurements: links between clusters, the sky from the points. The rule is an option of its own, `FirstHitRenderer(price=)`, off by default, as `small` was. The generator is that of WL150, not trained again.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/156/`. Scripts: `experiments/coflo156/`; trials and raw data in `results/coflo156/` (not tracked).

## 1. Result

| Dining Room, 512 x 512 | numbers a build holds, millions | patches that hold directions | ms a frame, 1 sample, without the Reconstructor | blocks of 8 x 8 pixels off all directions, % of the image mean (rms) | median pixel, % | the hundredth largest block, % |
| --- | --- | --- | --- | --- | --- | --- |
| all directions | 594.8 | 2,302 of 4,055 | 57.6 | 0.00 | 0.000 | 0.00 |
| small=0.04 | 51.8 | 480 of 4,055 | 17.1 | 0.54 | 0.023 | 1.36 |
| price=2e-5 | 43.4 | 1,080 of 4,055 | 18.3 | 0.46 | 0.019 | 1.16 |
| price=4e-5 | 25.3 | 813 of 4,055 | 16.0 | 0.57 | 0.019 | 1.53 |
| price=7e-5 | 10.0 | 392 of 4,055 | 13.3 | 0.87 | 0.054 | 2.43 |

The first column of errors is what the owner's question is about: how far an image is from that of the states with all directions. Against path tracing the three do not differ to speak of:

| PSNR, sRGB, white at 1, dB | all directions, without the Reconstructor | small=0.04, without the Reconstructor | price=4e-5, without the Reconstructor | all directions, with it | small=0.04, with it | price=4e-5, with it |
| --- | --- | --- | --- | --- | --- | --- |
| 1 sample a pixel | 25.71 | 25.71 | 25.71 | 36.22 | 36.21 | 36.22 |
| 2 samples a pixel | 29.03 | 29.02 | 29.02 | 38.03 | 38.03 | 38.04 |
| 4 samples a pixel | 31.54 | 31.54 | 31.54 | 39.14 | 39.14 | 39.13 |
| 8 samples a pixel | 33.38 | 33.38 | 33.38 | 39.61 | 39.61 | 39.60 |
| 16 samples a pixel | 34.46 | 34.46 | 34.46 | 39.78 | 39.78 | 39.77 |
| 64 samples a pixel | 35.44 | 35.45 | 35.44 | 39.88 | 39.88 | 39.87 |

| with the light and the objects turned: blocks off all directions, % | small=0.04 | price=4e-5 |
| --- | --- | --- |
| as it is | 0.53 | 0.60 |
| light at 60 | 0.29 | 0.25 |
| light at 140 | 0.69 | 0.60 |
| light at 295 | 0.09 | 0.08 |
| objects turned | 0.57 | 0.70 |

## 2. The rule

`small=0.04` let the smallest patches of the scene that together hold 4 % of its area keep their flux alone. Area stood in for the light that is lost, the 4 % were picked from trials of 2 and 4 %, and a larger wall made more of the furniture flat.

With `price=p` a patch takes, of the forms that its response has, the one at which

    (its area / the area of a nominal patch) x albedo x strayed  +  p x (numbers + 230 where it holds more than the flux)

is least (`coflo.transport.split_states.worth`). `strayed` is measured on the compiled response: of the light that a form sends for light that arrives evenly from all sides, the share that leaves in another direction bin than with the whole response. So a direction is held where it puts right more than p of the light that falls on a nominal patch. The 230 are what a patch that holds directions at all costs a build beside its numbers, in
numbers: the frame times of four rules follow 0.0034 ms a patch and 0.065 ms a million floats.

- What enters is the patch's own area, its albedo and its response: no light, no pose, no other surface. That a patch grows changes nothing for the others (a test). On an analytic surface all patches take the form that the most demanding one asks for, since its joins ask for one kind of state.
- p remains a number that somebody chooses, as the size of a patch, the `eps` of the links or the tolerance of the kept factors. It says what an error may cost and not how much of a scene is to be spoiled.
- Even light is an assumption. A glazed cup in the sun is worth more than the rule thinks: most of what is left of the difference lies on the ceramics on the table.

## 3. What it took

- **The rule as handed over** (rule 2, the price; whole patches or fewer singular directions) was no better than `small`: at the same frame time the image was off by 0.92 to 0.96 % in place of 0.54, whatever the price. Its rule 1, light held as it arrives, was not built: with links between clusters most of the light of a coupling is held so already (`Later`), and what is left was not looked into.
- **Forms bin by bin.** The ceramics showed why: their glaze is a narrow lobe on a diffuse base, whose singular values fall slowly. 129 singular directions left 7.5 % of the light astray, the flux alone 9.4. How much light comes from each of the 64 direction bins, 64 numbers, leaves 2.2 %; for the white plastic of the chairs 2.8 % in place of 5.4 with 65 singular directions. The lattices of hats within the bins (4, 9 and 16 a bin) follow.
  Metals keep their singular directions. `coflo.transport.lobes.shorter` makes all of them and drops those that are no better than a shorter one. Every form keeps the flux.
- **One part for many materials.** Responses that hold the light bin by bin hold the same numbers of what arrives, whatever they answer. They share a part of the state, and each patch is answered by its own (`split_states.Part`): 5 parts in place of 11, 17.7 -> 16.1 ms, the image equal to 1e-7.

## 4. What this does not do

- `small` is still there, for comparison. Whether it goes, and whether `price` becomes the default, is the owner's decision.
- One scene and one generator. LR3 and BMW27 were not drawn with the rule.
- The 230 and the frame times are those of this card.
- With the light as it is and with the objects turned the image is a little farther from the full states than with `small`, with the light turned it is nearer (section 1).

## Tests

64 files OK, none not (every test file of the package, on an exported copy of `fdac5b8b`).
