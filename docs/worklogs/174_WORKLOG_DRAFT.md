# WL174 — TITLE

Append-only record. A new number: the diagnosis "16 samples against a finer reference" that worklog 164 (section 5, B7, and section 10) left open. The owner classifies.

- Date: 2027-01-02, 19:28 to END. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`; torch may take 13.6 GB (`set_per_process_memory_fraction(.85)`), one program at a time through `results/coflo150a/gpu.sh`, every process under `results/coflo150a/capped.py` (30 GB). Five sessions shared the lock.
- Authority: the owner's directive of 2027-01-02, item B7 (`evaluation/164/sources/00_directive.txt`), handed to this agent by the controller of the optimisation session. A first attempt at this item was cut off after twelve minutes and left nothing.
- **What kind of progress this is:** a measurement of fidelity behind a hand-set constant (worklog 164, section 7: representation and fidelity). It is neither a runtime optimisation nor a selective update of learned Global factors: no frame gets shorter by it and no learned factor is kept or renewed differently. No default changes, nothing is trained. `coflo/` gets three arguments for comparisons, `ClusterRelation(segments=, rays=, partial=)`; the defaults are the code as it was, to the bit.
- Code: COMMIT on the branch `worktree-wf_631177d4-bb4-4` (a worktree at `.claude/worktrees/wf_631177d4-bb4-4`), made on Canonical CoFLO `eba26ba3`. All runs used the `coflo/` of that worktree (every log starts with the folder that `coflo` came from); the code before the change was run from a copy of `eba26ba3` (`results/coflo174/before`).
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
- The relation of the room of `tests/test_coflo_cluster_relation.py` (658 patches, 122,535 links, 64,648 entries) by the code of `eba26ba3` and by this code: the same sha256 over links, entries, fans, clear cells, used nodes and laid light, `efed592e7cec496b095cbff383e017169b2264dfb1869461cadc143cfe129fd5` (`results/coflo174/room_before.log`, `room_now.log`; script `experiments/coflo174/room.py`). This was the probe before any other launch, with the prediction written down.
- `tests/test_coflo_relation_samples.py`: the default is the same program object as `segments=16, rays=16`, compiled without a define, and its digest is the recorded one of `eba26ba3` (recorded for the RTX 5080; on another device the test says that it has no record and checks the rest); the segments and rays of the finer sets hold those of the coarser ones bit by bit; an update after moves leaves what a new start finds, with finer sets and with `partial`; `partial` leaves every link that its sixteen do not see in part as the default has it. TESTS

## 3. How it was measured

- **Scenes, on the partition in force:** LR3 with its shelf as worklogs 163 and 166 have it (7,152 patches; lamps, no environment; carrier of `results/coflo140d/shelf`), at rest and with the sofa 40 cm further back ("sofa 40 cm" of `experiments/coflo140c/moves.json`); the Spaceship among pillars of worklog 162 (8,228 patches), frames 0 and 16 of the measured motion. 640 x 360. No sealed motion of the benchmark is used.
- **Every order composed** (`compose.explicit_total`, 16 orders): no generator is in any image. No Reconstructor. Images without camera noise as far as 256 samples go (16 images of 16 samples), **the same numbers of the camera, of the source points and of the chains in every arm**, so two arms differ by their relation alone.
- **Every arm is a renderer built anew at the state.** In LR3 everything then stands and every segment of every link is kept as a bit. Among the pillars the ship is a body of its own from the start: the links between ship and ground are made anew at every build with all their segments, and of the standing links whose way meets the other body (4 % of all) only the number that pass is kept; for these the link statistics take the share by the first 16 and 64 segments from the arms with 16 and 64 of the same process (same links, same segments: section 2).
- **Arms** (segments of a link, rays of a bin): 16, 16 (the default); 64, 16; 256, 16; 16, 64; 16, 256; 256, 256; 256, 16 partial; the default with seed 1 of renderer and camera (`16,16,s1`), and with seed 1 of the renderer alone (`16,16,r1`).
- **The judge** is path tracing: for the pillars the 32,768 samples of worklog 162; for LR3 Mitsuba's path tracer on the adapter's camera rays, depth 17 (the 16 orders and what is emitted), no Russian roulette, in two halves with seeds of their own (`experiments/coflo174/path_traced.py`; at rest 4,016 + 4,040 samples a pixel, SOFA_SAMPLES with the sofa moved). Among our own arms the finest (256, 256) is a reference among our own only.
- **Numbers.** Error of an arm: relative L2 against path tracing of means over blocks of 8 x 8 pixels, linear light, in % (also pixel by pixel, the light as sum over sum, PSNR of the shown images). Gain of a finer arm: error of the default less its own, in percentage points: above zero where it is nearer to path tracing.
- **From the relation with 256 segments** (the coarser sets are within it): how many links each set sees whole, in part, not at all; for every patch the share of its directions that its links fill (`far_factors` with the coefficients of each set), and the part of it through links of a kind; the same weighted by the light that falls on the senders (their albedo left out; senders whose state holds directions count as dark there). **The incident light of every receiver** that the relation brings (all orders from the second; the sum of `explicit_total` before its last response) is compared between arms on the patches whose state holds the flux itself (4,553 of 7,152 in LR3; 8,140 of 8,228 among the pillars).

**The rejection condition, written down before the first number** (`results/coflo174/PROGRESS.md`, 19:36; worklog 164 states none for B7, the words are the directive's): *"16 is a visible defect" is rejected when the finer arm is not nearer to path tracing than 16 by more than the camera's noise-free seeds differ, in the whole image and in the regions lit through gaps.* Made operational, by me, at the same time:

- whole image: the pixels whose middle shows a patch of the carrier;
- regions lit through gaps, from the relation with 256 segments: (a) **half**: pixels whose patch gets at least half of what its links fill of its directions through links seen in part; (b) **tenth**: the tenth of the pixels with the largest such share;
- noise: what the error of the default differs by between seed 0 and seed 1 (renderer and camera); in LR3 also what the gain differs by between the two halves of the reference; the larger of the two (added 19:50, before any image existed);
- rejected: gain <= noise for every finer arm, in the whole image and both regions, in every scene and state. Supported: gain > noise in the whole image somewhere. Mixed: only in a region or only in one scene.

**What was added beside the rule, and when.**
- After the first table of the pillars had been read and before any number of LR3: the regions (a) and (b) turned out to be most of the image (among the pillars 61 % and 44 % of the pixels: almost half of all links are seen in part, the ground takes all its far light through such links; the "tenth" has ties). Two sharper regions were added, **narrow**: the tenth of the pixels whose patch gets most of its far light through links with a visible share of at most one sixteenth, and **unseen**: the same for links of which all sixteen segments are stopped though the 256 find a way. And the arm `16,16,r1`, since seed 1 of the camera is camera noise of 256 samples (4.6 % a pixel among the pillars) and hides what two askings of the state differ by. Both are shown beside the stated rule; the verdict is by the rule as written.
- After the first numbers of LR3 at rest: the 64 segments were found not to be among the 256 (their ends were, the pairing of the two ends was not; the 16 were nested from the start, and the test that would have said so had not run yet). The pairing was changed (section 2) and **every arm with more than 16 segments was run again**; the first tables are kept (`results/coflo174/superseded/`) and say the same in every verdict. VERIFY

## 4. What the sixteen segments make of the links

From the relation with 256 segments; the 16 and the 64 are within it (in LR3 at rest, where every segment is kept as a bit, the first 16 and the first 64 of the 256 agree with the arms of 16 and 64 on every one of 1,346,244 links).

@@links@@

- **One or two links in a hundred are not seen by their sixteen segments though a way is open** (1.2 to 2.4 % of the links). They carry little: 0.04 to 0.13 % of what all links fill of the receivers' directions, and as little by the light on their senders.
- **Narrow ways** (a visible share of at most one sixteenth): 2 to 5 % of the links, 0.12 to 0.47 % of what the links fill. The sixteen read 41 % of them as nothing and the others as one sixteenth or more: the reviewer's example, in numbers.
- **The larger part of the error goes the other way:** links of which all sixteen pass and not all 256 are as many, and they carry 2.4 to 5 % of what the links fill. The two kinds nearly cancel in the sum: all that the links fill comes out +0.03 to +0.05 % (LR3) and -0.08 to -0.09 % (pillars) with 16 against 256.
- Link by link the share by 16 is off from the share by 256 by 0.04 (rms); 68,000 to 75,000 links (4 to 6 %) by more than one sixteenth, 3,100 to 3,300 by more than a quarter.
- **Per receiver** it does not cancel as well: the far light of a patch (weighted by the light on its senders) is off by 0.24 % (LR3) and 0.90 % (pillars) in L2 over the patches; one patch in ten by more than 2.9 to 6.6 %, and 145 to 382 patches by more than 20 %. These are mostly patches with little far light (the L2, which weighs by light, is small).

## 5. The incident light of the receivers, arm against arm

What the relation brings to every patch through all orders, on the patches whose state holds the flux, against the default:

@@incident@@

- More segments change the incident light by 0.22 to 0.25 % (L2 over the patches) in both scenes; the sum by less than 0.1 %. Two askings of the default differ by 0 (LR3 at rest: the seed of the renderer changes nothing in its states), 0.02 % (sofa moved) and 0.07 % (pillars): the change is above that, three to twelve times.
- More rays change it more: 0.6 % in LR3, 2 to 3.5 % among the pillars.
- So the fixed samples are not noise below the noise: they move the light of single receivers by more than two askings do. Whether that shows is the next section.

## 6. The images

@@images@@

The errors against path tracing are those of the whole composition with every order explicit (5.3 % in LR3, 1.3 to 1.5 % among the pillars); the arms differ in the second and third decimal.

Our own arms against the default (what a finer set changes in the picture at all):

@@among@@

**The gain over the default, by the stated rule** (above zero: nearer to path tracing):

@@gain_whole@@

@@gain_half@@

@@gain_tenth@@

Beside the rule (section 3), the two sharper regions:

@@gain_narrow@@

@@gain_unseen@@

- **Segments.** No arm with more segments is nearer to path tracing, in any scene, state or region of the rule. Among the pillars the change is a tenth of the noise. In LR3 the finer segments are *farther* by 0.006 to 0.018 points in the whole image (up to 0.12 in the regions), which is more than the noise there. The partial arm is within the noise among the pillars (+0.01) and farther in LR3.
- **Rays.** With 256 rays a bin the image is **nearer to path tracing in LR3, by 0.031 (rest) and 0.035 (sofa moved) of 5.35 points**, ten times the noise of the rule, in the whole image and in every region (0.09 to 0.20 points there). With 64 rays it is not (+0.001 and -0.017 in the whole image). Among the pillars more rays are farther by 0.03 to 0.04 points, which is below the noise of two askings (0.06 to 0.08).
- **Sizes.** 256 rays change the picture of LR3 by 0.73 % (blocks) and bring it 0.03 points nearer: six thousandths of the error. More segments change it by 0.17 to 0.19 %. Among the pillars every finer arm changes the picture by 0.03 to 0.13 %, where two askings of the default differ by 0.6 to 0.9 %.

## 7. The arm that refines only links seen in part

`partial`: the 240 other segments only for links of which some of the sixteen pass and some do not (28 to 44 % of the links in these states).

- **What it misses,** from section 4: every link whose sixteen are all stopped though a way is open (21,535 to 30,399 links; 0.04 to 0.13 % of what the links fill): it has exactly the links of the default. And it leaves alone the links of which all sixteen pass and not all 256 (25,771 to 37,791; 2.4 to 5 % of what the links fill), which is the larger error of the two.
- So it does not come nearer to the 256 than the 16 do in the sum: what all links fill is +0.03 to +0.06 % against 256 by its rule (16: +0.03 to +0.05 % in LR3, -0.08 to -0.09 % among the pillars), and +0.05 to +0.20 % by the light on the senders: it adds light where links seen in part are seen a little better, and takes none away where links seen whole are not whole.
- In the images it is not nearer to path tracing by the rule anywhere (section 6).

## 8. What the finer sets cost

What the relation holds at a state, every order composed (no generator):

@@holds@@

A frame in motion with the scene's generator (state build and image), medians of 40 frames after 70; the images of these runs are not compared (the generators were trained on the relation with sixteen of each):

@@times_lr3@@

@@times_pillars@@

TIMES_TEXT

## 9. Verdict against the condition

**Mixed**, in the words of the rule (gain above the noise in the whole image, in one scene only), and the two sixteens come out differently:

- **The 16 segments of a link: "a visible defect" is rejected.** No finer set of segments, and not the partial rule, is nearer to path tracing than the sixteen by more than the noise, in the whole image or in the regions lit through links seen in part, in either scene; in LR3 they are farther. The sixteen segments do misread links (section 4) and do move the light of single receivers (section 5), but path tracing does not tell the pictures apart in favour of more segments.
- **The 16 rays of a direction bin: not rejected in LR3.** 256 rays are nearer to path tracing there by 0.03 points of 5.35, above the noise in the whole image and in every region, at rest and with the sofa moved; 64 rays are not. Among the pillars more rays are not nearer (farther, within the noise).
- By the owner's rule (where path tracing does not tell two treatments apart, the faster stays): for the segments the sixteen stay. For the rays path tracing does tell 256 from 16 in LR3, by six thousandths of the error, at the cost of section 8.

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
