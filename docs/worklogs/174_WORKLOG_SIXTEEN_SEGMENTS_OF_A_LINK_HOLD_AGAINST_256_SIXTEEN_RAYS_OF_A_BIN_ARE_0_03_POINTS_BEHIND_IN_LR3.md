# WL174 — Sixteen segments of a link hold against 256; sixteen rays of a direction bin are 0.03 points behind 256 in LR3

Append-only record. A new number: the diagnosis "16 samples against a finer reference" that worklog 164 (section 5, B7, and section 10) left open. The owner classifies.

- Date: 2027-01-02, 19:28, to 2027-01-03, 01:07. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`; torch may take 13.6 GB (`set_per_process_memory_fraction(.85)`), one program at a time through `results/coflo150a/gpu.sh`, every process under `results/coflo150a/capped.py` (30 GB). Five sessions shared the lock. Device time of this item: about 33 minutes (the sum of its holds of the lock, `results/coflo174/PROGRESS.md`; 7 of them a test file that did not end, section 2).
- Authority: the owner's directive of 2027-01-02, item B7 (`evaluation/164/sources/00_directive.txt`), handed to this agent by the controller of the optimisation session. The work was cut off four times and taken up again each time from `results/coflo174/PROGRESS.md`: a first attempt ended after twelve minutes and left nothing; the second (19:28 to 21:30) built the arguments and took every image; the PC stopped at 21:32 and again at 22:18 (a third attempt, 22:13 to 22:18, only repaired a test); the fourth (22:39 to about 23:06; cut off without a stop of the PC, whose last start was 22:18:45) took the frame times and the tests and wrote the text; the fifth (2027-01-03, from 00:38) ran three more test files, read every number of the text against the tables (two sentences were corrected: section 11), and made the evaluation folder and the commit. Section 11 says what was checked and taken again after the two stops.
- **What kind of progress this is:** a measurement of fidelity behind a hand-set constant (worklog 164, section 7: representation and fidelity). It is neither a runtime optimisation nor a selective update of learned Global factors: no frame gets shorter by it and no learned factor is kept or renewed differently. No default changes, nothing is trained. `coflo/` gets three arguments for comparisons, `ClusterRelation(segments=, rays=, partial=)`; the defaults are the code as it was, to the bit.
- Code: `468c9024` on the branch `worktree-wf_ff805404-069-3` (a worktree at `.claude/worktrees/wf_ff805404-069-3`), made on Canonical CoFLO `eba26ba3`; its `coflo/` is that of `65f5d963` (21:28), unchanged since. The runs until 21:30 were made in the worktree `.claude/worktrees/wf_631177d4-bb4-4` (branch `worktree-wf_631177d4-bb4-4`, commits `1282b79d`, `88b8be26`, `65f5d963`), those from 22:39 on in the worktree named first, which was set to `65f5d963` and given the four files that were uncommitted in the other (a test and three scripts); the `coflo/` of the two was compared file by file and is the same. Every log starts with the folder that `coflo` came from. The arms with 16 segments were run on `88b8be26`, the arms with more segments on `65f5d963`; between the two only the pairing of the segments beyond the sixteenth changed (section 3). The code before the change was run from a copy of `eba26ba3` (`results/coflo174/before`).
- Evaluation: `evaluation/174/`. Scripts: `experiments/coflo174/`. Raw data: `results/coflo174/` of the main checkout (not tracked), with `PROGRESS.md`, the record of what was decided when.

## 1. The question

The relation among the surfaces (`coflo/transport/cluster_relation.py`, `.cu`) decides what two things see of each other by a fixed number of samples that carry no random number:

- **a link** (a patch that receives, a patch or a cluster of patches that sends, far apart) is tested by **16 segments**. Their ends are the middles of the 4 x 4 cells of the patches, one for each sixteenth of the area that each side shows the other (`aimed`); the segment from the k-th place of the one side ends at the place (7 k + 3) mod 16 of the other (`partner`). The link brings the share of the segments that pass: a multiple of one sixteenth;
- **a direction bin of a patch** (64 bins a patch here) is looked into by **16 rays**, one from each of the 4 x 4 cells, each into another of the 4 x 4 places of the bin (`place_in_bin`): what they meet close by becomes the entries of the near part, and which cells see past it (`clear`) decides where the light of the far links lands on the patch.

The same samples at every build: their error is a function of the poses and does not average out over frames (`docs/heuristics.md` files it under noise and says so). With 16 equal samples a visible share of 2 % reads as 0 or as 6.25 %. Worklog 164 (B7) called it "never varied" and "worth measuring before anything is built"; the claim to test here: **the sixteen are a visible defect.**

**Where the 16 is written.** `cluster_relation.cu`: `constexpr int SEGMENTS = 16`, one constant for both uses: the loops and the pairing of `aimed`, `partner`, `aim`, `aim_stood`, `aim_again`, `see`, `see_again` (segments), `place_in_bin`, `pick`, `look`, `place`, `found`, `count`, `tell` (rays); beside it the layout of a link, whose segments are 16 + 16 bits of one number (`BITS`) and 16 of another (`SPARE`), read by `review`, `kept`, `far_changes`; the 4 x 4 places of a bin in `ray` (`place / 4`, `place % 4`). `cluster_relation.py`: `SEGMENTS = 16` in the sizes of the segment ends, of the rays' hits and of the launches. The rays are also tied to another sixteen that is not a sample count: the 4 x 4 cells of a patch (`CELLS`, `clusters.cuh`), from whose middles all segments and rays start. (`cell_relation.py` has a `FINE = 16` and `lobes.cu`, `borders.cu` an `NPHI 16`: other things.)

## 2. What was built

`ClusterRelation(segments=16, rays=16, partial=False)`, reached from the renderer as `FirstHitRenderer(clusters=dict(segments=.., rays=.., partial=..))`. Each pair of numbers is a program of its own (the kernel source compiled with `LINK_SEGMENTS`, `BIN_RAYS`); **the default defines nothing**, and the source then is, token for token where numbers are computed, the code as it was.

- **segments**: 16, 32, 64, 128 or 256 of a link. Every sixteenth of the area shown gets 2, 4, 8 or 16 places at equal steps, one of which is its middle, the place of the default. Segment `share * 16 + k` is the place of that share in the k-th sixteenth, and the shares are numbered coarser sets first (the middle; the lower edge; the two quarters; the four eighths; ..). The other end: the sixteenth as before, and among the shares that came together an odd factor (one to one). **So the sets are nested at every level:** the segments 0 .. 15 of any set are the default's, the first 64 of 256 are those of 64. A link between things that stand keeps what the default found of it; a finer set only adds segments. (With an even number of places a sixteenth, the set as a whole lies half a step low in the area shown: the first place of the first sixteenth is its edge.)
- With more than 16 segments the link holds how many of them face each other and pass (two numbers in `BITS`), and the segments themselves lie as bits beside the links (`masks` [links, 3, segments / 32]: facing; passing what stands; asked again at an update), so that the update after an edit still asks only the segments whose way meets the box of a shape that moves. `segment_counts()` reads from them what every coarser set within says of each link.
- **rays**: 16, 64 or 256 of a direction bin: every cell of the patch sends 1, 4 or 16 of them, each into another of the 4 x 4 places of the bin (the first as before; then two places further along one axis, the other, both; then the rest: with 256 every cell looks into every place). Nested too: the rays 0 .. 15 of a bin are the default's. An entry counts a cell by the share of its rays that end on the sender; which cells see past what is near stays one bit a cell (`clear`, read by the coupling): a cell is clear if fewer than half of its rays end on something near, which with one ray is the rule as it was.
- **partial**: with more than 16 segments, the others are asked only of a link that its first sixteen see in part. A link whose sixteen all pass or are all stopped is what they say.
- **What the finer sets do not refine.** All ends and all starts are still the middles of the 4 x 4 cells of a patch, and a bin still has its 4 x 4 places. The finer sets pair more of them (256 rays: all 16 x 16 pairs of a cell and a place; 256 segments: up to 16 sender places for every cell of the receiver, and 256 places of a cluster). A way narrower than the spacing of the cells that no pair of middles passes stays unseen by every arm here. "Finer reference" means this and no more.
- With more than 16 segments the ends of the segments of standing links (2 KB a link at 256) are made when a shape first moves, not at the first build; with 16 as before.

**The default to the bit.**
- The relation of the room of `tests/test_coflo_cluster_relation.py` (658 patches, 122,535 links, 64,648 entries) by the code of `eba26ba3` and by this code: the same sha256 over links, entries, fans, clear cells, used nodes and laid light, `efed592e7cec496b095cbff383e017169b2264dfb1869461cadc143cfe129fd5` (`results/coflo174/room_before.log`, `room_now.log`, and `room_final.log` for the code as it is committed; script `experiments/coflo174/room.py`). This was the probe before any other launch, with the prediction written down, and it was asked again at the end (23:00).
- `tests/test_coflo_relation_samples.py`: the default is the same program object as `segments=16, rays=16`, compiled without a define, and its digest is the recorded one of `eba26ba3` (recorded for the RTX 5080; on another device the test says that it has no record and checks the rest); the segments and rays of the finer sets hold those of the coarser ones bit by bit; an update after moves leaves what a new start finds, with finer sets and with `partial`; `partial` leaves every link that its sixteen do not see in part as the default has it. Run on the final code at 22:59 (`results/coflo174/tests_samples.log`, `tests_cluster_relation.log`): `test_coflo_relation_samples` 6 tests, no failure, none skipped, 11 s; `test_coflo_cluster_relation` 15 tests, no failure, 27 s. Three more files that build the relation or the renderer on it, by default, on 2027-01-03 (`tests_others.log`, 00:49; `tests_first_hit.log`, `tests_links.log`, 01:04): `test_coflo_first_hit_renderer` 4 tests, `test_coflo_first_hit` 16 tests, `test_coflo_links` 31 tests: no failure, none skipped (8, 21 and 9 s). (The new test file had not ended within 400 s at 20:10 and was not run again before the stops: one of its tests built a dictionary of all links once for every link. That is repaired; no kernel was at fault.)
- On the same room (`room_final.log`): the sets of 32, 64, 128 and 256 segments each hold all 122,535 links of the default with the default's sixteen segments, and every coarser set lies within every finer one, level by level; 237, 316, 349 and 351 links more are found that none of the first sixteen passes.

## 3. How it was measured

- **Scenes, on the partition in force:** LR3 with its shelf as worklogs 163 and 166 have it (7,152 patches; lamps, no environment; carrier of `results/coflo140d/shelf`), at rest and with the sofa 40 cm further back ("sofa 40 cm" of `experiments/coflo140c/moves.json`); the Spaceship among pillars of worklog 162 (8,228 patches), frames 0 and 16 of the measured motion. 640 x 360. No sealed motion of the benchmark is used.
- **Every order composed** (`compose.explicit_total`, 16 orders): no generator is in any image. No Reconstructor. Images without camera noise as far as 256 samples go (16 images of 16 samples), **the same numbers of the camera, of the source points and of the chains in every arm**, so two arms differ by their relation alone.
- **Every arm is a renderer built anew at the state.** In LR3 everything then stands and every segment of every link is kept as a bit. Among the pillars the ship is a body of its own from the start: the links between ship and ground are made anew at every build with all their segments, and of the standing links whose way meets the other body (4 % of all) only the number that pass is kept; for these the link statistics take the share by the first 16 and 64 segments from the arms with 16 and 64 of the same process (same links, same segments: section 2).
- **Arms** (segments of a link, rays of a bin): 16, 16 (the default); 64, 16; 256, 16; 16, 64; 16, 256; 256, 256; 256, 16 partial; the default with seed 1 of renderer and camera (`16,16,s1`), and with seed 1 of the renderer alone (`16,16,r1`).
- **The judge** is path tracing: for the pillars the 32,768 samples of worklog 162; for LR3 Mitsuba's path tracer on the adapter's camera rays, depth 17 (the 16 orders and what is emitted), no Russian roulette, in two halves with seeds of their own (`experiments/coflo174/path_traced.py`; at rest 4,016 + 4,040 samples a pixel, 4,000 + 4,032 with the sofa moved). Among our own arms the finest (256, 256) is a reference among our own only.
- **Numbers.** Error of an arm: relative L2 against path tracing of means over blocks of 8 x 8 pixels, linear light, in % (also pixel by pixel, the light as sum over sum, PSNR of the shown images). Gain of a finer arm: error of the default less its own, in percentage points: above zero where it is nearer to path tracing.
- **From the relation with 256 segments** (the coarser sets are within it): how many links each set sees whole, in part, not at all; for every patch the share of its directions that its links fill (`far_factors` with the coefficients of each set), and the part of it through links of a kind; the same weighted by the light that falls on the senders (their albedo left out; senders whose state holds directions count as dark there). **The incident light of every receiver** that the relation brings (all orders from the second; the sum of `explicit_total` before its last response) is compared between arms on the patches whose state holds the flux itself (4,553 of 7,152 in LR3; 8,140 of 8,228 among the pillars).

**The rejection condition, written down before the first number** (`results/coflo174/PROGRESS.md`, 19:36; worklog 164 states none for B7, the words are the directive's): *"16 is a visible defect" is rejected when the finer arm is not nearer to path tracing than 16 by more than the camera's noise-free seeds differ, in the whole image and in the regions lit through gaps.* Made operational, by me, at the same time:

- whole image: the pixels whose middle shows a patch of the carrier;
- regions lit through gaps, from the relation with 256 segments: (a) **half**: pixels whose patch gets at least half of what its links fill of its directions through links seen in part; (b) **tenth**: the tenth of the pixels with the largest such share;
- noise: what the error of the default differs by between seed 0 and seed 1 (renderer and camera); in LR3 also what the gain differs by between the two halves of the reference; the larger of the two (added 19:50, before any image existed);
- rejected: gain <= noise for every finer arm, in the whole image and both regions, in every scene and state. Supported: gain > noise in the whole image somewhere. Mixed: only in a region or only in one scene.

**What was added beside the rule, and when.**
- After the first table of the pillars had been read and before any number of LR3: the regions (a) and (b) turned out to be most of the image (among the pillars 63 to 66 % and 44 to 46 % of the pixels, in LR3 27 to 29 % and 10 %: almost half of all links are seen in part, the ground takes all its far light through such links; the "tenth" has ties). Two sharper regions were added, **narrow**: the tenth of the pixels whose patch gets most of its far light through links with a visible share of at most one sixteenth, and **unseen**: the same for links of which all sixteen segments are stopped though the 256 find a way. And the arm `16,16,r1`, since seed 1 of the camera is camera noise of 256 samples (4.6 % a pixel among the pillars) and hides what two askings of the state differ by. Both are shown beside the stated rule; the verdict is by the rule as written.
- After the first numbers of LR3 at rest: the 64 segments were found not to be among the 256 (their ends were, the pairing of the two ends was not; the 16 were nested from the start, and the test that would have said so had not run yet). The pairing was changed (section 2) and **every arm with more than 16 segments was run again**; the first tables are kept (`results/coflo174/superseded/`) and say the same: of 60 cells (LR3 at rest and pillars frame 0; six arms; five regions) none has another verdict, the gains in the regions of the rule differ by at most 0.0015 points, those in the two sharper regions by up to 0.04 (`results/coflo174/old_pairing.txt`, `experiments/coflo174/old_pairing.py`).

## 4. What the sixteen segments make of the links

From the relation with 256 segments; the 16 and the 64 are within it (in LR3 at rest, where every segment is kept as a bit, the first 16 and the first 64 of the 256 agree with the arms of 16 and 64 on every one of 1,346,244 links).

*the links of the relation with 256 segments*

|  | LR3, rest | LR3, sofa moved | pillars, frame 0 | pillars, frame 16 |
| --- | --- | --- | --- | --- |
| links | 1,346,244 | 1,894,257 | 1,259,890 | 1,258,384 |
| of them seen by the 256 (a share above zero) | 1,346,244 | 1,365,502 | 1,071,063 | 1,072,757 |
| seen in part by 256 | 584,446 (43.41 %) | 587,540 (31.02 %) | 611,788 (48.56 %) | 613,298 (48.74 %) |
| .. they fill, of all that the links fill | 23.78 % | 23.50 % | 45.33 % | 45.43 % |
| all 16 stopped, a way open by 256 | 21,535 (1.60 %) | 21,773 (1.15 %) | 30,399 (2.41 %) | 30,229 (2.40 %) |
| .. they fill | 0.038 % | 0.046 % | 0.132 % | 0.133 % |
| .. by the light on the senders | 0.027 % | 0.033 % | 0.119 % | 0.118 % |
| all 16 pass, not all 256 | 37,258 (2.77 %) | 37,791 (2.00 %) | 25,854 (2.05 %) | 25,771 (2.05 %) |
| .. they fill | 2.43 % | 2.39 % | 4.99 % | 4.91 % |
| narrow ways: a visible share of at most 1/16 by 256 | 41,190 (3.06 %) | 41,338 (2.18 %) | 59,773 (4.74 %) | 59,796 (4.75 %) |
| .. they fill | 0.123 % | 0.128 % | 0.470 % | 0.467 % |
| .. of them read as 0 by 16 | 16,687 (40.51 %) | 16,954 (41.01 %) | 24,410 (40.84 %) | 24,304 (40.64 %) |
| share by 16 against share by 256, link by link: mean / rms | 0.0123 / 0.0451 | 0.0086 / 0.0376 | 0.0131 / 0.0429 | 0.0132 / 0.0433 |
| .. links off by more than 1/16 / 2/16 / 4/16 | 69,603 / 15,099 / 3,184 | 68,224 / 14,813 / 3,098 | 74,300 / 17,124 / 3,202 | 74,757 / 17,168 / 3,280 |
| all that the links fill: 16 against 256 | +0.053 % | +0.025 % | -0.081 % | -0.091 % |
| .. 64 against 256 | +0.015 % | +0.007 % | -0.061 % | -0.061 % |
| .. by the light on the senders: 16 / 64 against 256 | +0.023 % / +0.008 % | +0.004 % / +0.005 % | -0.099 % / -0.113 % | -0.114 % / -0.117 % |
| .. the partial rule against 256: filled / by the light | +0.041 % / +0.058 % | +0.032 % / +0.053 % | +0.057 % / +0.204 % | +0.055 % / +0.201 % |
| links whose share by the first 16 (64) was taken from the arm with 16 (64) and differs from the kept bits | 0 (0) | 148,167 (155,088) | 11,094 (11,941) | 11,481 (12,387) |
| far light of a receiver, 16 against 256 (by the light on the senders): L2 over the patches | 0.242 % | 0.247 % | 0.904 % | 0.903 % |
| .. median / 90th / 99th hundredth of the patches | 0.21 % / 3.48 % / 51.7 % | 0.21 % / 2.89 % / 57.1 % | 0.45 % / 6.56 % / 93.2 % | 0.46 % / 6.37 % / 95.6 % |
| .. patches off by more than 5 % / 20 %, of | 403 / 153, of 4876 | 385 / 145, of 4876 | 909 / 382, of 7527 | 891 / 371, of 7528 |

- **One or two links in a hundred are not seen by their sixteen segments though a way is open** (1.2 to 2.4 % of the links). They carry little: 0.04 to 0.13 % of what all links fill of the receivers' directions, and as little by the light on their senders.
- **Narrow ways** (a visible share of at most one sixteenth): 2 to 5 % of the links, 0.12 to 0.47 % of what the links fill. The sixteen read 41 % of them as nothing and the others as one sixteenth or more: the reviewer's example, in numbers.
- **The larger part of the error goes the other way:** links of which all sixteen pass and not all 256 are as many, and they carry 2.4 to 5 % of what the links fill. The two kinds nearly cancel in the sum: all that the links fill comes out +0.03 to +0.05 % (LR3) and -0.08 to -0.09 % (pillars) with 16 against 256.
- Link by link the share by 16 is off from the share by 256 by 0.04 (rms); 68,000 to 75,000 links (4 to 6 %) by more than one sixteenth, 3,100 to 3,300 by more than a quarter.
- **Per receiver** it does not cancel as well: the far light of a patch (weighted by the light on its senders) is off by 0.24 % (LR3) and 0.90 % (pillars) in L2 over the patches; one patch in ten by more than 2.9 to 6.6 %, and 145 to 382 patches by more than 20 %. These are mostly patches with little far light (the L2, which weighs by light, is small).

## 5. The incident light of the receivers, arm against arm

What the relation brings to every patch through all orders, on the patches whose state holds the flux, against the default:

*incident light of the receivers against the default: sum, % / L2 over the patches, % / patches off by more than 5 % / by more than 20 %*

| segments, rays | LR3, rest | LR3, sofa moved | pillars, frame 0 | pillars, frame 16 |
| --- | --- | --- | --- | --- |
| the default, seed 1 (renderer and camera) | -0.000 / 0.000 / 0 / 0 | +0.007 / 0.020 / 4 / 0 | -0.024 / 0.068 / 190 / 45 | +0.035 / 0.075 / 183 / 44 |
| the default, seed 1 (renderer alone) | -0.000 / 0.000 / 0 / 0 | +0.007 / 0.020 / 4 / 0 | -0.024 / 0.068 / 190 / 45 | +0.035 / 0.075 / 183 / 44 |
| 64 segments | -0.065 / 0.248 / 47 / 23 | -0.068 / 0.245 / 46 / 23 | -0.059 / 0.224 / 302 / 91 | -0.060 / 0.222 / 298 / 82 |
| 256 segments | -0.097 / 0.247 / 55 / 24 | -0.086 / 0.238 / 55 / 24 | +0.010 / 0.221 / 331 / 91 | +0.011 / 0.219 / 353 / 93 |
| 256 segments, partial | +0.100 / 0.254 / 28 / 4 | +0.141 / 0.263 / 24 / 4 | +0.119 / 0.223 / 305 / 58 | +0.122 / 0.221 / 301 / 63 |
| 64 rays | -0.105 / 0.574 / 99 / 10 | -0.088 / 0.561 / 105 / 10 | -0.221 / 2.319 / 359 / 76 | -0.199 / 1.954 / 343 / 55 |
| 256 rays | -0.052 / 0.659 / 100 / 12 | -0.048 / 0.648 / 101 / 11 | -0.257 / 3.473 / 357 / 62 | -0.206 / 3.092 / 395 / 75 |
| 256 segments, 256 rays | -0.149 / 0.694 / 140 / 35 | does not fit | -0.247 / 3.483 / 619 / 158 | -0.194 / 3.108 / 642 / 161 |
| patches with light among those that hold the flux | 3009 | 3009 | 7239 | 7252 |

- More segments change the incident light by 0.22 to 0.26 % (L2 over the patches) in both scenes; the sum by less than 0.1 % with all segments asked, and by +0.10 to +0.14 % with the partial rule. Two askings of the default differ by 0 (LR3 at rest: the seed of the renderer changes nothing in its states), 0.02 % (sofa moved) and 0.07 % (pillars): the change is above that, three to twelve times.
- More rays change it more: 0.6 % in LR3, 2 to 3.5 % among the pillars.
- So the fixed samples are not noise below the noise: they move the light of single receivers by more than two askings do. Whether that shows is the next section.

## 6. The images

*images against path tracing, whole image: error of blocks of 8 x 8, % (light, %)*

| segments, rays | LR3, rest | LR3, sofa moved | pillars, frame 0 | pillars, frame 16 |
| --- | --- | --- | --- | --- |
| 16, 16 (**the default**) | 5.353 (-0.45) | 5.346 (-0.78) | 1.494 (-1.14) | 1.259 (-1.17) |
| the default, seed 1 (renderer and camera) | 5.351 (-0.45) | 5.342 (-0.77) | 1.567 (-1.20) | 1.336 (-1.15) |
| the default, seed 1 (renderer alone) | 5.353 (-0.45) | 5.344 (-0.77) | 1.552 (-1.20) | 1.320 (-1.15) |
| 64 segments | 5.371 (-0.49) | 5.359 (-0.83) | 1.503 (-1.15) | 1.269 (-1.18) |
| 256 segments | 5.362 (-0.52) | 5.352 (-0.84) | 1.497 (-1.14) | 1.264 (-1.17) |
| 256 segments, partial | 5.367 (-0.37) | 5.351 (-0.67) | 1.482 (-1.12) | 1.249 (-1.15) |
| 64 rays | 5.352 (-0.72) | 5.363 (-0.96) | 1.522 (-1.20) | 1.288 (-1.22) |
| 256 rays | 5.322 (-0.65) | 5.311 (-0.92) | 1.534 (-1.22) | 1.296 (-1.24) |
| 256 segments, 256 rays | 5.328 (-0.71) | does not fit | 1.537 (-1.23) | 1.300 (-1.25) |
| the two halves of the reference against each other | 0.465 | 0.470 | one image | one image |

The errors against path tracing are those of the whole composition with every order explicit (5.3 % in LR3, 1.3 to 1.5 % among the pillars); the arms differ in the second and third decimal.

Our own arms against the default (what a finer set changes in the picture at all):

*our own arms against the default, whole image: blocks, % / pixels, % / the largest difference of a block of the shown pictures (0 to 1)*

| segments, rays | LR3, rest | LR3, sofa moved | pillars, frame 0 | pillars, frame 16 |
| --- | --- | --- | --- | --- |
| the default, seed 1 (renderer and camera) | 0.072 / 1.364 / 0.0028 | 0.080 / 1.405 / 0.0048 | 0.954 / 4.550 / 0.0857 | 0.728 / 3.537 / 0.0628 |
| the default, seed 1 (renderer alone) | 0.000 / 0.000 / 0.0000 | 0.036 / 0.042 / 0.0045 | 0.884 / 3.438 / 0.0845 | 0.606 / 1.417 / 0.0592 |
| 64 segments | 0.188 / 0.200 / 0.0038 | 0.183 / 0.194 / 0.0040 | 0.036 / 0.036 / 0.0003 | 0.033 / 0.032 / 0.0004 |
| 256 segments | 0.171 / 0.178 / 0.0023 | 0.166 / 0.172 / 0.0024 | 0.032 / 0.032 / 0.0004 | 0.029 / 0.029 / 0.0003 |
| 256 segments, partial | 0.180 / 0.186 / 0.0029 | 0.186 / 0.192 / 0.0025 | 0.036 / 0.036 / 0.0004 | 0.031 / 0.031 / 0.0003 |
| 64 rays | 0.730 / 0.911 / 0.0246 | 0.685 / 0.878 / 0.0246 | 0.090 / 0.086 / 0.0011 | 0.075 / 0.071 / 0.0010 |
| 256 rays | 0.731 / 0.903 / 0.0223 | 0.689 / 0.858 / 0.0223 | 0.126 / 0.119 / 0.0014 | 0.105 / 0.099 / 0.0014 |
| 256 segments, 256 rays | 0.731 / 0.906 / 0.0220 | does not fit | 0.130 / 0.123 / 0.0014 | 0.110 / 0.103 / 0.0013 |

**The gain over the default, by the stated rule** (above zero: nearer to path tracing):

*gain over the default, whole image: percentage points of the block error (noise of the stated rule; noise of the state alone); **bold**: above the stated noise*

| segments, rays | LR3, rest | LR3, sofa moved | pillars, frame 0 | pillars, frame 16 |
| --- | --- | --- | --- | --- |
| 64 segments | -0.0181 (0.0017; 0.0002) | -0.0136 (0.0032; 0.0019) | -0.0087 (0.0728; 0.0579) | -0.0093 (0.0763; 0.0609) |
| 256 segments | -0.0091 (0.0017; 0.0001) | -0.0061 (0.0032; 0.0019) | -0.0032 (0.0728; 0.0579) | -0.0042 (0.0763; 0.0609) |
| 256 segments, partial | -0.0143 (0.0017; 0.0002) | -0.0055 (0.0032; 0.0019) | +0.0123 (0.0728; 0.0579) | +0.0105 (0.0763; 0.0609) |
| 64 rays | +0.0009 (0.0017; 0.0011) | -0.0172 (0.0032; 0.0019) | -0.0281 (0.0728; 0.0579) | -0.0282 (0.0763; 0.0609) |
| 256 rays | **+0.0309** (0.0023; 0.0023) | **+0.0348** (0.0032; 0.0019) | -0.0396 (0.0728; 0.0579) | -0.0365 (0.0763; 0.0609) |
| 256 segments, 256 rays | **+0.0245** (0.0022; 0.0022) | does not fit | -0.0427 (0.0728; 0.0579) | -0.0406 (0.0763; 0.0609) |
| pixels of the region | 230,400 | 230,400 | 230,267 | 230,350 |

*gain over the default, region (a): at least half through links seen in part: percentage points of the block error (noise of the stated rule; noise of the state alone); **bold**: above the stated noise*

| segments, rays | LR3, rest | LR3, sofa moved | pillars, frame 0 | pillars, frame 16 |
| --- | --- | --- | --- | --- |
| 64 segments | -0.0746 (0.0010; 0.0001) | -0.0691 (0.0082; 0.0078) | -0.0037 (0.1204; 0.0820) | -0.0046 (0.0750; 0.0936) |
| 256 segments | -0.0553 (0.0010; 0.0000) | -0.0498 (0.0082; 0.0078) | -0.0005 (0.1204; 0.0820) | -0.0020 (0.0750; 0.0936) |
| 256 segments, partial | -0.0317 (0.0010; 0.0010) | -0.0188 (0.0082; 0.0078) | +0.0069 (0.1204; 0.0820) | +0.0046 (0.0750; 0.0936) |
| 64 rays | -0.0361 (0.0010; 0.0001) | -0.0679 (0.0082; 0.0078) | -0.0493 (0.1204; 0.0820) | -0.0348 (0.0750; 0.0936) |
| 256 rays | **+0.0971** (0.0015; 0.0015) | **+0.0880** (0.0082; 0.0078) | -0.0677 (0.1204; 0.0820) | -0.0453 (0.0750; 0.0936) |
| 256 segments, 256 rays | **+0.0448** (0.0015; 0.0015) | does not fit | -0.0683 (0.1204; 0.0820) | -0.0472 (0.0750; 0.0936) |
| pixels of the region | 66,889 | 62,226 | 144,171 | 152,207 |

*gain over the default, region (b): the tenth most through links seen in part: percentage points of the block error (noise of the stated rule; noise of the state alone); **bold**: above the stated noise*

| segments, rays | LR3, rest | LR3, sofa moved | pillars, frame 0 | pillars, frame 16 |
| --- | --- | --- | --- | --- |
| 64 segments | -0.1150 (0.0015; 0.0015) | -0.1065 (0.0120; 0.0122) | -0.0037 (0.0410; 0.0808) | -0.0035 (0.0941; 0.0065) |
| 256 segments | -0.0542 (0.0014; 0.0007) | -0.0379 (0.0120; 0.0122) | -0.0020 (0.0410; 0.0808) | -0.0016 (0.0941; 0.0065) |
| 256 segments, partial | -0.0477 (0.0014; 0.0012) | -0.0278 (0.0120; 0.0122) | +0.0005 (0.0410; 0.0808) | +0.0016 (0.0941; 0.0065) |
| 64 rays | -0.0058 (0.0040; 0.0040) | -0.0271 (0.0120; 0.0122) | -0.0908 (0.0410; 0.0808) | -0.0878 (0.0941; 0.0065) |
| 256 rays | **+0.1206** (0.0016; 0.0016) | **+0.1214** (0.0120; 0.0122) | -0.1235 (0.0410; 0.0808) | -0.1162 (0.0941; 0.0065) |
| 256 segments, 256 rays | **+0.0741** (0.0014; 0.0009) | does not fit | -0.1257 (0.0410; 0.0808) | -0.1177 (0.0941; 0.0065) |
| pixels of the region | 23,362 | 23,408 | 101,559 | 104,894 |

Beside the rule (section 3), the two sharper regions:

*gain over the default, beside the rule: the tenth most through narrow ways: percentage points of the block error (noise of the stated rule; noise of the state alone); **bold**: above the stated noise*

| segments, rays | LR3, rest | LR3, sofa moved | pillars, frame 0 | pillars, frame 16 |
| --- | --- | --- | --- | --- |
| 64 segments | -0.0402 (0.0017; 0.0009) | -0.0430 (0.0112; 0.0095) | -0.0009 (0.6384; 0.5896) | -0.0008 (0.0596; 0.0415) |
| 256 segments | -0.0426 (0.0017; 0.0006) | -0.0479 (0.0112; 0.0095) | -0.0005 (0.6384; 0.5896) | +0.0000 (0.0596; 0.0415) |
| 256 segments, partial | -0.0060 (0.0017; 0.0006) | +0.0095 (0.0112; 0.0095) | +0.0008 (0.6384; 0.5896) | +0.0011 (0.0596; 0.0415) |
| 64 rays | -0.0374 (0.0038; 0.0038) | -0.1481 (0.0112; 0.0095) | -0.0163 (0.6384; 0.5896) | -0.0017 (0.0596; 0.0415) |
| 256 rays | **+0.1965** (0.0078; 0.0078) | **+0.1278** (0.0112; 0.0095) | -0.0317 (0.6384; 0.5896) | -0.0021 (0.0596; 0.0415) |
| 256 segments, 256 rays | **+0.1579** (0.0083; 0.0083) | does not fit | -0.0324 (0.6384; 0.5896) | -0.0020 (0.0596; 0.0415) |
| pixels of the region | 23,117 | 23,131 | 55,314 | 23,206 |

*gain over the default, beside the rule: the tenth most through links that 16 do not see: percentage points of the block error (noise of the stated rule; noise of the state alone); **bold**: above the stated noise*

| segments, rays | LR3, rest | LR3, sofa moved | pillars, frame 0 | pillars, frame 16 |
| --- | --- | --- | --- | --- |
| 64 segments | -0.0864 (0.0027; 0.0009) | -0.0970 (0.0092; 0.0122) | -0.0000 (0.0564; 0.0535) | -0.0009 (0.0771; 0.1165) |
| 256 segments | -0.0697 (0.0027; 0.0004) | -0.0522 (0.0092; 0.0122) | +0.0011 (0.0564; 0.0535) | -0.0009 (0.0771; 0.1165) |
| 256 segments, partial | -0.0436 (0.0027; 0.0006) | -0.0296 (0.0092; 0.0122) | +0.0032 (0.0564; 0.0535) | +0.0005 (0.0771; 0.1165) |
| 64 rays | **+0.0276** (0.0027; 0.0027) | **+0.0178** (0.0092; 0.0122) | +0.0002 (0.0564; 0.0535) | -0.0008 (0.0771; 0.1165) |
| 256 rays | **+0.1690** (0.0032; 0.0032) | **+0.1755** (0.0092; 0.0122) | -0.0004 (0.0564; 0.0535) | -0.0010 (0.0771; 0.1165) |
| 256 segments, 256 rays | **+0.1112** (0.0028; 0.0028) | does not fit | +0.0004 (0.0564; 0.0535) | -0.0019 (0.0771; 0.1165) |
| pixels of the region | 23,152 | 24,045 | 23,028 | 23,053 |

- **Segments.** No arm with more segments is nearer to path tracing, in any scene, state or region of the rule. Among the pillars the change is a tenth of the noise. In LR3 the finer segments are *farther* by 0.006 to 0.018 points in the whole image (up to 0.12 in the regions), which is more than the noise there. The partial arm is within the noise among the pillars (+0.01) and farther in LR3.
- **Rays.** With 256 rays a bin the image is **nearer to path tracing in LR3, by 0.031 (rest) and 0.035 (sofa moved) of 5.35 points**, ten times the noise of the rule, in the whole image and in every region (0.09 to 0.20 points there). With 64 rays it is not (+0.001 and -0.017 in the whole image). 256 of both are nearer at rest too (+0.024). Among the pillars more rays are farther by 0.03 to 0.04 points in the whole image, which is below the noise of the rule (0.07 to 0.08); in region (b) of frame 0 they are farther by 0.09 to 0.13 points, above the noise there (0.04); in frame 16 64 rays are within the noise of that region (0.09 against 0.09) and 256 rays are farther by more than it (0.12). (Farther, not nearer: the rule asks only whether a finer arm is nearer.) Beside the rule: in the region lit most through links that the sixteen do not see, 64 rays are nearer in LR3 as well (+0.03 and +0.02), though not in the whole image.
- **Sizes.** 256 rays change the picture of LR3 by 0.73 % (blocks) and bring it 0.03 points nearer: six thousandths of the error. More segments change it by 0.17 to 0.19 %. Among the pillars every finer arm changes the picture by 0.03 to 0.13 %, where two askings of the default differ by 0.6 to 0.9 %. The largest difference of one block of 8 x 8 in the shown pictures (0 to 1) is 0.022 to 0.025 with more rays in LR3, about six steps of an 8-bit picture; 0.002 to 0.004 with more segments, a step or less; at most 0.0014 in any finer arm among the pillars.

## 7. The arm that refines only links seen in part

`partial`: the 240 other segments only for links of which some of the sixteen pass and some do not (28 to 44 % of the links in these states).

- **What it misses,** from section 4: every link whose sixteen are all stopped though a way is open (21,535 to 30,399 links; 0.04 to 0.13 % of what the links fill): it has exactly the links of the default. And it leaves alone the links of which all sixteen pass and not all 256 (25,771 to 37,791; 2.4 to 5 % of what the links fill), which is the larger error of the two.
- So it does not come nearer to the 256 than the 16 do in the sum: what all links fill is +0.03 to +0.06 % against 256 by its rule (16: +0.03 to +0.05 % in LR3, -0.08 to -0.09 % among the pillars), and +0.05 to +0.20 % by the light on the senders: it adds light where links seen in part are seen a little better, and takes none away where links seen whole are not whole.
- In the images it is not nearer to path tracing by the rule anywhere (section 6).

## 8. What the finer sets cost

What the relation holds at a state, every order composed (no generator):

*what the relation holds, and memory, every order composed (arms.py)*

| segments, rays | LR3, rest: links / entries / relation GB / torch GB | pillars, frame 0: links / entries / relation GB / torch GB |
| --- | --- | --- |
| 16, 16 (**the default**) | 1,324,709 / 444,669 / 0.53 / 6.4 | 1,245,027 / 770,022 / 0.49 / 5.6 |
| 64 segments | 1,342,285 / 444,669 / 0.41 / 6.4 | 1,257,290 / 770,022 / 0.84 / 6.2 |
| 256 segments | 1,346,244 / 444,669 / 0.51 / 6.9 | 1,259,890 / 770,022 / 2.21 / 8.5 |
| 256 segments, partial | 1,324,709 / 444,669 / 0.51 / 6.9 | 1,245,027 / 770,022 / 2.18 / 8.5 |
| 64 rays | 1,324,709 / 583,319 / 0.95 / 6.9 | 1,245,027 / 969,904 / 0.98 / 6.1 |
| 256 rays | 1,324,709 / 676,609 / 2.60 / 9.4 | 1,245,027 / 1,132,618 / 2.87 / 9.7 |
| 256 segments, 256 rays | 1,346,244 / 676,609 / 2.58 / 9.3 | 1,259,890 / 1,132,618 / 4.59 / 10.9 |

A frame in motion with the scene's generator (state build and image), medians of 40 frames after 70; the images of these runs are not compared (the generators were trained on the relation with sixteen of each):

*a frame in motion, LR3, the sofa moving: with the scene's generator, no Reconstructor, from the edit to the idle device, medians of 40 frames*

| segments, rays (the launch) | 4 samples, ms | 1 sample, ms | of it the step update, ms | first build, s | torch at most, GB | relation with bits and segment ends, GB | links asked an update | rays asked an update |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16, 16 (**the default**) (11.9 GB of the device allowed) | 25.8 | 24.5 | 6.0 | 25.5 | 8.2 | 0.54 | 941,254 | 1,084,324 |
| 256 segments (11.9 GB of the device allowed) | does not fit |  |  |  |  |  |  |  |
| 256 rays (11.9 GB of the device allowed) | does not fit |  |  |  |  |  |  |  |
| 64 segments (11.9 GB of the device allowed) | 36.9 | 35.5 | 17.4 | 4.0 | 8.8 | 1.01 | 948,559 | 1,084,324 |
| 64 rays (11.9 GB of the device allowed) | 32.0 | 30.7 | 12.1 | 4.0 | 8.7 | 0.96 | 941,254 | 4,340,713 |
| 256 segments, partial (11.9 GB of the device allowed) | does not fit |  |  |  |  |  |  |  |
| 256 segments, 256 rays (11.9 GB of the device allowed) | does not fit |  |  |  |  |  |  |  |
| 16, 16 (**the default**) (13.5 GB allowed) | 25.8 | 24.5 | 6.0 | 25.4 | 8.2 | 0.54 | 941,254 | 1,084,324 |
| 256 segments (13.5 GB allowed) | 113.3 | 112.1 | 92.6 | 4.5 | 12.4 | 2.86 | 950,438 | 1,084,324 |
| 256 rays (13.5 GB allowed) | 68.9 | 67.7 | 45.5 | 4.1 | 12.2 | 2.60 | 941,254 | 17,373,071 |
| 256 segments, partial (13.5 GB allowed) | 95.2 | 94.3 | 74.9 | 4.3 | 12.4 | 2.84 | 945,651 | 1,084,324 |
| 256 segments, 256 rays (13.5 GB allowed) | does not fit |  |  |  |  |  |  |  |

steps of the default at 4 samples, ms: {'update': 6.0, 'chains': 1.1, 'source': 2.4, 'geometry': 0.73, 'generator': 1.57, 'response': 2.56, 'coupling': 8.06, 'assemble': 0.86}

the default asked 2 times: 25.82, 25.81 ms at 4 samples, 24.53, 24.52 ms at 1 sample

*a frame in motion, pillars, the measured motion: with the scene's generator, no Reconstructor, from the edit to the idle device, medians of 40 frames*

| segments, rays (the launch) | 4 samples, ms | 1 sample, ms | of it the step update, ms | first build, s | torch at most, GB | relation with bits and segment ends, GB | links asked an update | rays asked an update |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16, 16 (**the default**) (11.9 GB of the device allowed) | 22.7 | 20.9 | 12.1 | 43.4 | 6.2 | 0.49 | 392,653 | 589,209 |
| 64 segments (11.9 GB of the device allowed) | 27.8 | 26.0 | 17.4 | 10.9 | 6.8 | 0.84 | 393,419 | 589,209 |
| 64 rays (11.9 GB of the device allowed) | 31.2 | 29.0 | 20.3 | 10.7 | 6.7 | 0.98 | 392,653 | 2,356,468 |
| 256 segments (11.9 GB of the device allowed) | 69.8 | 67.8 | 58.9 | 11.3 | 9.1 | 2.21 | 393,926 | 589,209 |
| 256 rays (11.9 GB of the device allowed) | 78.6 | 73.4 | 63.7 | 11.0 | 10.5 | 2.87 | 392,653 | 9,425,042 |
| 256 segments, partial (11.9 GB of the device allowed) | 72.7 | 63.4 | 57.8 | 11.0 | 9.1 | 2.18 | 393,483 | 589,209 |
| 256 segments, 256 rays (11.9 GB of the device allowed) | does not fit |  |  |  |  |  |  |  |
| 16, 16 (**the default**) (11.9 GB of the device allowed, asked again at the end) | 22.9 | 20.9 | 12.1 | 10.5 | 6.3 | 0.49 | 392,653 | 589,209 |

steps of the default at 4 samples, ms: {'update': 12.08, 'chains': 5.06, 'source': 8.12, 'trace': 4.88, 'geometry': 1.13, 'generator': 1.42, 'response': 1.07, 'coupling': 4.83, 'assemble': 0.23}

the default asked 2 times: 22.66, 22.87 ms at 4 samples, 20.93, 20.95 ms at 1 sample

- **LR3, the sofa moving** (frame at 4 samples / at 1 sample): the default 25.8 / 24.5 ms. 64 segments 36.9 / 35.5 (+11.1 ms), 256 segments 113.3 / 112.1 (+87.5), the partial rule 95.2 / 94.3 (+69.4); 64 rays 32.0 / 30.7 (+6.1), 256 rays 68.9 / 67.7 (+43.1). Peak device memory of torch: 8.2 GB by default, 8.7 to 8.8 with 64 of either, 12.2 to 12.4 with 256 of either; 256 of both does not fit into 13.5 GB. The arms with 256 did not fit into the 11.9 GB that the scene's helper allows by default and were run again with 13.5 GB allowed (`COFLO140C_DEVICE=.85`), with the default beside them.
- **Spaceship among pillars, the measured motion:** the default 22.7 / 20.9 ms. 64 segments 27.8 / 26.0 (+5.2), 256 segments 69.8 / 67.8 (+47.1), the partial rule 72.7 / 63.4 (+50.1 at 4 samples, +42.5 at 1); 64 rays 31.2 / 29.0 (+8.6), 256 rays 78.6 / 73.4 (+55.9). Peak: 6.2 GB by default, 6.7 to 6.8 with 64, 9.1 with 256 segments, 10.5 with 256 rays; 256 of both does not fit into 11.9 GB (not asked again with more).
- **Noise of the times:** the default asked twice: 25.82 and 25.81 ms at 4 samples, 24.53 and 24.52 at 1 (LR3, two launches, 21:26 and 22:49); 22.66 and 22.87, 20.93 and 20.95 (pillars, first and last arm of one launch). Every other arm was asked once.
- Nearly all of the added time is the renderer's step `update`, the relation after the edit (LR3: 6.0 ms by default, 17.4 with 64 segments, 92.6 with 256, 12.1 with 64 rays, 45.5 with 256; among the pillars 12.1, 17.4, 58.9, 20.3, 63.7). With more rays the entries grow too (LR3 443,789 to 673,870 with 256 rays), and the generator's step with them (1.6 to 4.5 ms).
- **These are the costs of arms built to compare, not to be fast.** The update finds the ends of all segments of every link that it makes anew, also in the partial arm, which asks the scene less and still saves little (18 of 87 ms in LR3, nothing at 4 samples among the pillars); the launches were only scaled, not tuned. The numbers bound from above what a finer set must cost; they are not what it would cost if it were built for speed.
- At a state without motion (table above, every order composed): the relation with its bits and segment ends grows from 0.5 GB to 2.2 GB (256 segments, pillars), 2.6 to 2.9 GB (256 rays) and 4.6 GB (both).

## 9. Verdict against the condition

**Mixed**, in the words of the rule (gain above the noise in the whole image, in one scene only), and the two sixteens come out differently:

- **The 16 segments of a link: "a visible defect" is rejected.** No finer set of segments, and not the partial rule, is nearer to path tracing than the sixteen by more than the noise, in the whole image or in the regions lit through links seen in part, in either scene; in LR3 they are farther. The sixteen segments do misread links (section 4) and do move the light of single receivers (section 5), but path tracing does not tell the pictures apart in favour of more segments.
- **The 16 rays of a direction bin: not rejected in LR3.** 256 rays are nearer to path tracing there by 0.03 points of 5.35, above the noise in the whole image and in every region, at rest and with the sofa moved; 64 rays are not. Among the pillars more rays are not nearer (farther, within the noise).
- By the owner's rule (where path tracing does not tell two treatments apart, the faster stays): for the segments the sixteen stay. For the rays path tracing does tell 256 from 16 in LR3, by six thousandths of the error, and as built they cost 43 ms more of a frame there (25.8 to 68.9 ms at 4 samples) and 4 GB more of device memory; 64 rays cost 6 ms and are not nearer. Whether that difference is worth that time is the owner's to say; the rule as the owner stated it covers only what path tracing does not tell apart.
- **Kept apart:** nothing here is a runtime optimisation and nothing concerns the selective update of the learned Global factors. What the nesting keeps valid after an edit are the relation's standing links (geometry), not learned factors.

## 10. Limits and confounds

- **What "finer" is here.** All ends and starts are the middles of the 4 x 4 cells, all directions the middles of 4 x 4 places of a bin (section 2). A way that no pair of cell middles passes is unseen in every arm. A reference with ends spread inside the cells, or with more cells, was not built.
- **The rays' `clear` stays one bit a cell** (majority of the cell's rays; a tie counts as not clear). That rule is mine and was not varied. Part of what "256 rays" change may be this rule and not the rays.
- **Nearer is not the same as more right.** Ours is darker than path tracing in every arm (-0.45 to -1.2 % of the light) from other causes, and the errors of 5.3 % and 1.5 % are the whole composition's. More rays make both scenes darker still (LR3 -0.2 %, pillars -0.1 %), and the block error falls in LR3 and rises among the pillars. A finer set can be nearer or farther by meeting or missing another error; this measurement cannot tell that apart.
- **The noise in LR3 is very small** because its states do not depend on the seed of the renderer at rest: a gain of 0.03 points is "above the noise" there and would not be among the pillars. The reference's two halves differ by 0.47 % a block; the gain differs between the halves by 0.002 points.
- **The regions of the rule are wide** (section 3): almost half of all links are seen in part, so "lit through links seen in part" is most of the floor. The sharper regions were chosen after the first table of the pillars.
- **The incident light** is compared only on patches whose state holds the flux (64 % of LR3's patches, 99 % of the pillars'), and the weighting by the light on the senders leaves out their albedo and counts senders that hold directions as dark.
- **Two scenes, two states each, one camera each**, every arm built anew at the state. No motion is in the images; flicker over frames was not looked at (the samples are fixed, so a standing link does not flicker; a link made anew at every frame can).
- The links between the ship and the ground are made anew at every build; for the standing links whose way meets the other body the segments by set are taken from the arms (section 3).
- With an even number of places a sixteenth, the finer sets of segments lie half a step low in the area shown (section 2); not corrected.
- **The generators were trained on the relation with sixteen of each.** So no image with a generator is compared here, and what the finer entries (more rays) would do to a trained generator is not known.
- **Frame times** are of one launch an arm (section 8), and of arms that were not built for speed.

## 11. After the two stops of the PC: what was checked, what was taken again

The PC stopped at 21:32 and at 22:18 (a blue screen in the exit of a short program; the lock script was repaired before this attempt began).

- **Written between 21:20 and 21:32** in `results/coflo174`: `times_lr3.json` and `.log` (21:26), `times_pillars.log` (21:24; a run that had failed at the generator's file, nothing to keep), the four `table_*.json` / `.txt`, the four `regions_*.npy` and `tables.md` (21:29). All are whole: they parse, none holds a NUL byte, `times_lr3.log` ends with its exit line. The tables and regions were nevertheless **made again** from the files of the arms at 22:43 and are byte for byte those of 21:29 (kept in `results/coflo174/made_2129/`). The files of the arms themselves (`arms_*.npz`, `reference_*.npz`) were written between 20:32 and 21:13, outside both windows, and were read whole when the tables were made again (compressed archives, checked as they are read).
- **Written between 22:13 and 22:19:** `PROGRESS.md` (whole) and `hold_a.log` (empty: the tests of the third attempt had not started). In the worktree: `markdown.py`, `report174.py` and the test file (22:17, 22:18): whole, compared line by line with the commit before. No compiled kernel in the cache (`%LOCALAPPDATA%/coflo/kernels`) was written in either window.
- **The fourth attempt ended between 23:06 and 23:24** without a stop of the PC (the system's last start is 22:18:45). Its last launch, the renderer's test file, had not begun (`hold_c.log` empty); nothing else was being written. The fifth attempt ran that launch and one more with two test files, and read the text of this worklog against `tables.md` and the files of the times, number by number: two sentences were wrong and are corrected (section 5: the incident light changes by up to 0.26 %, not 0.25, counting the partial arm with the sofa moved; section 6: among the pillars, region (b), frame 16, 256 rays are farther by more than the noise, not within it). Neither touches the verdict.
- **No measured number had to be taken again because of damage.** Taken again for other reasons: the frame times of the pillars (the launch of 21:24 had failed: `results/coflo162/three/pillars.generator` is a text file that names the weights, `results/coflo140e/trained/pillars_many_1.pt`); the frame times of the LR3 arms with 256, which had not fit into 11.9 GB (22:48, with 13.5 GB allowed, and the default again beside them: 25.81 ms against 25.82 at 21:26); the tests, which had never ended (section 2). `evaluation/174` of 21:28 was made anew from the final data.

## 12. What was not done

- **Scenes:** no Dining Room, BMW27, Lego, and of the Spaceship scenes only the pillars. One placement of LR3's sofa beside rest.
- **No motion in the images:** what a link made anew at every frame does over frames (a share that steps by sixteenths as a thing moves) was not looked at; only two frames of the pillars' motion, each built anew.
- **No image with a generator** in any finer arm, and no Reconstructor anywhere.
- **256 segments with 256 rays:** no image with the sofa moved (did not fit into 11.9 GB; not asked again with 13.5), no frame time in either scene (does not fit).
- **32 and 128 segments** are arguments and were run on the test room only (section 2), in no scene.
- **The rule for `clear` with more rays** (half of a cell's rays) was not varied; neither were the places of the finer segments or rays (one pattern each).
- **A reference finer than the 4 x 4 cells** of a patch (section 10) was not built.
- **Of `tests/`** five files were run on this code: the new `test_coflo_relation_samples`, `test_coflo_cluster_relation`, `test_coflo_first_hit_renderer`, `test_coflo_first_hit`, `test_coflo_links` (section 2). Not run: `test_coflo_first_hit_tracer`, `test_coflo_medium_first_hit`, `test_coflo_relation_generator`, `test_coflo_scene_kernel` and every file that does not build the relation. By default the kernel source is compiled without a define and the relation of the test room has the digest it had before.
- `docs/Architecture.md`, `docs/heuristics.md` and the plans were not touched (the controller's).

## 13. Own assessment (not a verdict)

- The reviewer's example is real link by link (four narrow ways in ten read as nothing, the others as a sixteenth or more) and it does not reach the picture: the misread links are many and small, the two directions of the error nearly cancel for a receiver with much light, and the receivers that are off by a fifth are those with little far light.
- The one place where the rule says "nearer" is weaker than the word. It holds for 256 rays and not for 64; it is 0.03 points of an error of 5.35 that has other causes; it counts as above the noise only because LR3's states do not depend on a seed, so that the noise of the rule is the camera's alone; among the pillars the same arm is farther; and the arm carries a rule of mine (`clear` by half of a cell's rays) that was not varied. I read it as: more rays change LR3's picture measurably (0.7 % of a block, ten times what two askings differ by), and this measurement cannot say that the change is towards the truth.
- What the fixed samples cost is therefore not shown to be visible in a still picture of these two scenes. It was not looked at where it would show first if it shows: in motion, as links made anew change their share in steps of a sixteenth.

## 14. Hand-set values that this batch brings

In `coflo/`, all behind arguments whose default is the code as it was:

- the sets that can be asked: 16, 32, 64, 128, 256 segments of a link (16 times a power of two: 2 to 16 places in every sixteenth of the area shown); 16, 64, 256 rays of a bin (1, 4 or 16 from each of the 4 x 4 cells). Reason: the finer sets must hold the sixteen, and a cell has 4 x 4 places of a bin to look into;
- where the finer samples lie: the places of a sixteenth at equal steps with the coarser sets first (`share_of`), the other end of a segment by an odd factor within each group of shares (`partner`), the places of a cell's rays by turns of two places along each axis (`place_in_bin`). Reason: nesting at every level; one pattern, not varied;
- **a cell is `clear` if fewer than half of its rays end on something near** (`found`, more than 16 rays only; a tie is not clear). Reason: the coupling reads one bit a cell; with one ray a cell it is the rule as it was. Not varied (section 10).

In the measurement only (`experiments/coflo174`, in no code under `coflo/`): the half of region (a) and the tenth of region (b) and of the two sharper regions; a narrow way as a visible share of at most one sixteenth; blocks of 8 x 8 pixels; 16 orders; 16 images of 16 samples; 4,000 samples a half of LR3's reference, depth 17; 70 frames of warm-up and 40 measured.

## 15. Files

- `coflo/transport/cluster_relation.py` (`ClusterRelation(segments=, rays=, partial=)`, `segment_counts()`), `coflo/transport/cluster_relation.cu` (`LINK_SEGMENTS`, `BIN_RAYS`); `tests/test_coflo_relation_samples.py`.
- `experiments/coflo174/`: `arms.py` (the arms: images, incident light, link statistics), `path_traced.py` (LR3's reference), `table.py` (errors, regions, gain, noise, verdict by the rule), `times.py`, `room.py` (the digest of the test room; the finer sets there), `run_tests.py`, `markdown.py` and `worklog.py` (this worklog's tables from the data), `old_pairing.py`, `report174.py`, `run.sh`, `hold.sh` (several scripts in one hold of the lock), `first.py`.
- `results/coflo174/` of the main checkout (not tracked): `arms_*.npz` / `.json` / `.log`, `reference_*.npz`, `table_*.json` / `.txt`, `regions_*.npy`, `times_*.json` / `.log`, `tests_*.log`, `hold_*.log`, `room_*.log`, `tables.md`, `old_pairing.txt`, `superseded/`, `made_2129/`, `before/` (the code of `eba26ba3`), `PROGRESS.md`.
- `evaluation/174/`: `index.html`, `index.pdf`, eight figures, `summary.json` (every number of this worklog), `manifest.json`.
