# WL164 — Independent review of Canonical CoFLO: where the cost lies, what is already there, which hand-set values could go

Append-only record. A new number: the review is the start of a line of work (165: chain surfaces, 166: source cache without an environment), not a follow-up of 163. The owner classifies.

- Date: 2027-01-02, 13:10 to 15:25. Machine: the local PC; nothing was run on a GPU.
- Authority: the owner's directive of 2027-01-02, "Canonical CoFLO Architecture Optimization & Heuristic Elimination, Independent Technical Review" (`evaluation/164/sources/00_directive.txt`). It carried the proposals and 19 factual claims (C01 to C19) of an external design reviewer, to be checked and not to be taken over.
- Code: `Canonical_CoFLO` at `1622738e`, clean. `coflo/` is the same as at `7a20b6ff`, the state the external reviewer had read. `docs/heuristics.md` describes `dc43c291`.
- **Static review only (class D0).** No code was changed, nothing was rendered, trained or timed. Every number below is a past measurement, traced to the worklog or plan that is named; raw data under `results/` is mostly deleted or untracked, and no checkpoint was opened.
- Method: nine read-only verifiers checked the claims against the code and the original worklogs (their full texts with file and line: `evaluation/164/sources/verifiers/`). I read `generator.py`, `kept_factors.py`, `split_states.worth`, `first_hit._take_sky` and `_update`, `standing_light.py`, `compose.coflo_total`, `docs/heuristics.md`, `docs/Architecture.md`, the plans and WL149A myself.
- **This text is the second revision.** Two reports were given to the owner in the conversation (`01_first_report_as_delivered.md`, `02_second_report_as_delivered.md`). The owner passed on the external reviewer's answers to both (`03_...`, `04_...`). Where an answer showed a statement of the reports to be wrong or too strong, it is corrected here; section 9 lists every such change. Where the reviewer and I still read the evidence differently, both readings stand side by side.
- Classes of further evidence, as the directive defines them: D1 analysis of stored results or checkpoints; D2 new runs with existing models; D3 new targets; D4 retraining.
- Own readings are marked as such. The owner decides what is built.

## 1. Result in short

**What the review found to be there already.** The external proposals asked in part for things the code has: responses held by their singular directions above a tolerance; a rate-distortion rule for the directions a state holds; shrinkage of sky and chain maps in the empirical Wiener form; factors reused by what they depend on; the first response answered as a difference where only a moving shape changed the light; the meetings of patch borders found once at setup; steps of a build in streams beside each other.

**Where the cost lies.** In LR3 the source state is 35.6 ms of a build of 60.0 ms (59 %), because every reuse of light from the sources is switched on only in scenes with an environment. The generator is 1.5 ms there. The work on generator and relation of the last weeks was not where LR3 loses its time.

**What is not verified.** The two exceptions for chain surfaces (flux alone, `COARSE` = 4) were checked on one scene in which 1.4 % of the light is scattered twice or more, and against our own images, not against path tracing.

| candidate | verdict of this review (second revision) | external reviewer's position after both reports |
| --- | --- | --- |
| A1 factors by what they depend on | needs a new architecture and training; first a diagnosis of subspaces on existing weights | keep; go as far as the diagnosis, no training |
| A2 no dense relation matrix | worth it for memory, not for time | keep, weight raised (scalability) |
| A3 adaptive spatial state | not enough evidence; a finer lattice alone has no source of information established | on hold, hypothesis kept; find the effective resolution first |
| A4 joint of place and direction | past evidence says little gain; one diagnosis without training is cheap | not dropped; the diagnosis is worth it |
| A5 incremental composition | refuted by WL161A, dropped | agrees |
| A6 execution on the GPU | mostly done; what is left is named, not measured on the present code | performance track |
| A7 importance in training | not enough evidence for any cause | more analysis worth it, no retraining now |
| A8 source cache without an environment | directly applicable | first in the performance track |
| B1 what the rule counts as error | to be verified; linked with B5 | with B5 |
| B2 price from a budget | partly solved; a memory budget is a real gain | keep, memory budget first |
| B3 reuse by sensitivity | 0.1 stays; refinement of the choice refuted on small rooms only | low priority |
| B4 partition by an error | the greedy geometric form was tested in WL129, dropped; one rule for the patch size is left | agrees |
| B5 chain surfaces | not enough evidence | **first check of fidelity** |
| B6 borders by projection | little gain | on hold, agrees |
| B7 fixed samples of the relation | never measured | worth measuring |
| B8 rank of the generator | not enough evidence | analyse with A1 |
| C-A cover test | partly solved (WL158B, 158F) | |
| C-B smoothing by the noise | solved in form; the multiples stay | |
| C-C 1 % and 2 % | stay | |
| C-D path depth | stays | |
| C-E position in octaves | a split by frequency band is a new candidate; needs training | kept as a candidate |
| C-F placements | range is the user's; little to gain inside it | |
| C-G Reconstructor up to 64 samples | stays | |

**Order the owner set** (2027-01-02, with the reviewer's closing judgement): first the check of the chain surfaces, beside it the source cache without an environment; then the cheap diagnoses on existing weights. No new generator and no new representation now.

## 2. The present structure and where its time goes

- **Composition** (`coflo.transport.compose.coflo_total`): q = S s, E1 = C q, E = generator(geometry, s), G = S(E1 + E), R = S(E1 + C G). Three responses, two couplings. Without a generator R = S E1.
- **Generator** (`coflo/transport/generator.py`):
  - A token of 128 numbers per patch from 27 features (position, normal, tangent, log area, 16 response features, open share; 60 more with ten octaves of the position, a setting of the training drivers) and three rounds of messages `F @ msg(t)` with a mean over all patches.
  - c `[64 bins, 3, 16, 5]` and a `[64, 3, 16 modes, 16]` read the token, the bin's direction in the world and in the patch, and a bin embedding. Q `[3, 24, 16]` and P `[3, 16, 24]` read the token alone.
  - Not as the external sketch has it: the latent g is one `[3, 24]` vector for the whole scene, so the learned Global operator has rank 24 at most per colour; the 16 node modes are one set of free parameters shared by all patches; the relation F enters through the tokens alone.
- **Reuse of factors** (`kept_factors.py`): at a change of geometry all tokens, Q and P are made again; c and a are made again on a patch whose token is further than 0.1 (relative L2) from the token they were made from, or whose normal or tangent changed by more than 0.1 (a chord, nearly radians). The comparison is with the making, so nothing adds up over edits.
- **Times** (RTX 5080, 4 samples, development motion, 2027-01-01, steps by `update()` without a view, so they follow each other; from `docs/plans/ROOM_LIT_BY_LAMPS_FRAME_TIME.md`):

| ms | Dining Room | LR3 |
| --- | --- | --- |
| source state | 1.8 | 35.6 |
| update (poses, scene for kernels, relation's rays) | 3.3 | 9.6 |
| coupling | 3.9 | 7.9 |
| responses | 0.9 | 3.4 |
| generator | 0.7 | 1.5 |
| build | 12.2 | 60.0 |
| frame by `update(view=)` | 13.6 | 62.6 |

  Earlier records give the generator 2.4 to 2.6 ms (WL157, WL160), of which making c and a is 0.66 ms (Dining Room) and 1.48 ms (Spaceship, WL161A). The Spaceship has no table of steps after WL161A; its frame is 18.4 ms with and 13.5 without the generator. With a view the steps overlap, and their times must not be added.

## 3. The external claims

Verdicts: right / wrong / was right, differs now / cannot be checked. The evidence with file and line is in the verifiers' texts.

| claim | verdict | condition or correction |
| --- | --- | --- |
| C01 what the generator depends on | right | 16 of the 27 features are of the material, not of the geometry |
| C02 rule of reuse, 0.1 | right | compared with the token of the making, not of the build before |
| C02 BMW27 numbers (4.6 -> 6.2 %, 13 %, 100 %, 4.7 -> 7.5 %) | right | other denominators: WL140B the car's 6,534 patches, WL160 all 17,797; the 100 % follow from the turn test (0.262 rad > 0.1); WL140B's weights are not the present ones, and no pair kept / anew exists for the retrained ones |
| C03 cost of the factors | right | 0.06 to 0.09 ms is c of the 204 and 638 to 703 patches made again in that frame |
| C04 trials without position | mostly right | three parts differ, next rows |
| C04 WL160 lost fidelity in pictures | was right, differs now | after the repair of the cover test the pictures are level |
| C04 WL160A: behind under equal training | wrong | trained over the whole floor the present generator is worse in all four rows (21.0 / 20.7 / 24.7 / 18.4 against 10.6 / 12.2 / 16.2 / 13.4 %) |
| C04 wrong targets touch the BMW27 numbers | wrong | Dining Room trainings only |
| C05 two dense matrices | right | made only with a generator; BMW27 2.52 GB by arithmetic of a recorded peak of 14.2 GB |
| C06 loss of WL140E | right | on surfaces the sums of the outgoing S E per direction and per place, not of the incident E |
| C06 the same for every training path | wrong | `train()` has the node term by default (chunk = 48); leaving it out was decided on a measurement (WL140A) |
| C07 StepShares | right | "half per visit" follows from 4 steps a record against 8 turns; in 140E's second stage no record is met twice |
| C08 12.6 / 13.0 / 23.3 % | right | not image errors: relative L2 of the flux per patch of the learned Global outgoing light on the ship's read patches; images with the same weights 0.93 to 2.25 % off; the ratio of light is of the whole scene |
| C09 form of the rule, `PRICE`, `HOLDS`, nominal area | right | `HOLDS` is charged only where a form holds more than one number |
| C10 armrest 15.2 / 0.4 % | numbers right, source wrong | WL158A section 4, not WL156 / 156A; light scattered twice, no generator, partition of 7,052 patches |
| C10 holds on the present code | cannot be checked | partition and cover rule changed since; no later record |
| C11 WL161B | right | an upper bound by trials that knew the error, frame 0, no generator; the patch size was made finer, not the lattice of a state |
| C12 sparse recomposition failed | right | the 8.2 / 16.4 ms of WL161 belong to an older commit; 1.4 / 0.6 ms were left when it was built |
| C12 its share in WL161A's gain | wrong | zero: built, slower, dropped; the gain is streams and host work |
| C13 environment and source cache | right | section 4.5 |
| C14 LR3 numbers | numbers right, source wrong | the plan's development table, not WL163 |
| C14 60.5 -> 47.1 ms | right, a frame time | untracked trial of 2026-12-30 at `422d9d56` on 7,052 patches |
| C15 flux alone, `COARSE` = 4 | right | section 4.4 |
| C15 "some" mirrors and glass | wrong | every non-diffuse patch on a chain surface, polished metal included |
| C16 1.4 / 12.2 / 17.9 % | numbers right | 12.2 and 17.9 are from WL140E and WL162 |
| C17 two rounds at borders | right | on the read state only; "a third blurs" is one object on a CPU bench |
| C18 fixed samples of visibility | right | no random number; the patterns move with the body |
| C18 size of the error, flicker | cannot be checked | 16 was never varied |
| C19 other constants | mostly right | next rows |
| C19 ten octaves and shares (0.95, 8) are values of `coflo/` | wrong | defaults there are 0 and None; set by drivers in `experiments/` |
| C19 `AROUND` covers LR3's sofa | was right, differs now | repaired in WL158B (picture 8.16 -> 7.70 %) |
| C19 1 % and 2 % derived from the noise | cannot be checked | a check after the value was set, on two operators |

**What the external reading had wrong and what matters of it.** Q and P are already made again at every build, so "put the dynamics into Q and P" is half in place. The "small image error" of WL158E is between our own images before and after (75 to 99 dB), not against path tracing. `COARSE` loosens the sender's limit of a link as well and does not test whether the receiving patch really holds its flux alone. The 23.3 % is no image error, and its cause is open. The dense matrices are not the main term of the recorded memory.

## 4. The five candidates read in full

### 4.1 A1: factors by what they depend on

- **Fact.** Per patch c has 15,360 numbers, a 49,152, Q and P 1,152 each. They are made in a stream of their own beside the first response and coupling.
- **Evidence.** WL149A kept one kind of factor from the start pose on all patches and measured what the generated light E is off by (median / largest, %, four rooms of 600 to 1,300 patches): c 0.000 to 0.016 / 0.07; Q 0.015 to 0.057 / 0.31; P 0.08 to 0.48 / 2.1; a 0.007 to 0.24 / 0.95.
  - **Corrected reading:** this says that E changed little when c was held under the light of those rooms. It does not say that c itself hardly changes; the light may not have asked for what changed. P, which is made anew at every build already, is the factor whose holding costs most.
- **Earlier trials.** WL145 (factors free of the pose, rays per edit: ruled unfit). WL160 RelayBody (all four from a fixed token, geometry by an explicit relay of form factors; behind in LR3's sofa 5.6 against 3.7 %, BMW27 6.8 against 4.7, Spaceship's stand 44 against 19; stopped on an open decision, not on accuracy). WL160 `carried` (no Q, P; stalled at 7 to 8 against 2.4 %). WL160B Relative (c, a read the bin directions as loaded: made again at a turn of 15 degrees 11 % in place of 100; BMW27 held 9.8 against 6.8 %). "c and a from a fixed token, Q and P from the present one" was not tried.
- **What a fixed a means.** Per colour E_p = B (a_p P_p g), with a_p of 1,024 by 16. A patch's incident Global light lies in 16 directions of a space of 1,024. Today both that subspace and the coordinates in it follow an edit; with a fixed a only the coordinates do; with a partly fixed a and a residual the subspace can change within limits.
- **Gain.** What goes is the making of c and a on the patches made again, 0.66 to 1.48 ms in the scenes and edits measured (not a bound for others), and it overlaps with other steps. Tokens, Q, P and the synthesis of E stay. The value of the candidate is a reusable operator that is complete, not time.
- **Diagnosis before any training (D1, D2 if stored records lack F).** With existing weights at several placements:
  1. least-squares residual of a_old P' against a_new P_new, free and with the factors kept non-negative;
  2. the singular values of the stacked receiver operators M_p = [a_1 P_1, a_2 P_2, ...] of a patch over placements (the reviewer's addition): mass within 16 supports a fixed basis, far beyond 16 speaks against one of this size, a few more modes speak for a fixed basis with a residual;
  3. the same for a alone, for a P, and for a P g under the light of the records, kept apart;
  4. for turned bodies, a left in the patch's frame against a turned with the bins.
  Only subspaces and E are compared: c and Q, P and a are each fixed only up to an invertible 16 by 16 matrix.
- **Rejection.** If the residual of E with a held and P adapted is larger than what the present rule (0.1) leaves at the same placements, holding the present a is a worse approximation than what is there. This cannot refute a generator trained for a fixed a; the spread of the subspaces over placements is the hint for that.
- **Verdict.** A new architecture and training would be needed. The diagnosis is worth its cost; training is on hold.

### 4.2 B3: reuse by sensitivity

- **Evidence.** WL149A: with 10 % of the patches made again, choosing them by the tokens' distance, by a distance weighted with the generator's derivatives (rank agreement with the true error 0.64 to 0.98 against 0.32 to 0.89) or by an oracle gave nearly the same deviation of E; the distance is at most 7 % (median of a room) and 12 % (one edit) behind the oracle. "Fewer patches made again do not show in the time." On BMW27 reuse costs more: 7.5 against 4.7 % and 6.2 against 4.6 %.
- **What that decides (corrected).** Which patches to choose at an equal number. It does not decide the least number for an equal fidelity; one point at 10 % is not the whole relation of cost and error. And it covers four small rooms.
- **How to judge reuse (corrected).** Against all factors made anew at the same geometry and light, where no tracing noise enters. Three errors are to be kept apart: against full regeneration; against the physical reference; what reuse adds to the error that is there anyway.
- **Mechanisms.** A true change of c or a costs what making them costs. A stored sensitivity per patch is the weighted distance of WL149A again. Weighting by the present light would let a factor pass that a later light needs; no rule may do that.
- **Verdict.** 0.1 stays as an engineering parameter with a sweep and without accumulation. Open evidence (D2): on BMW27 or LR3, all anew against the present rule against an oracle at the same number, and "c, a kept with Q, P new" against "all four kept", to see where BMW27's gap comes from. No new mechanism before that shows a gap.

### 4.3 B2: price of a number from a budget

- **Fact.** A patch takes the form k with the least (A_p / nominal) x albedo x strayed_k + price x (numbers_k + 230 where numbers_k > 1). `strayed` is the share of the flux that leaves in another outgoing bin under even incident light, one number per form and material. The choice is made once at construction; no pose and no light enter. Not decided by the rule: chain surfaces (flux alone), analytic surfaces (the largest form any of its patches picks), the Playground (no price).
- **Evidence.** WL156, Dining Room, 1 sample: 2e-5: 43.4 M floats, 18.3 ms, blocks 0.46 % off; 4e-5: 25.3 M, 16.0 ms, 0.57 %; 7e-5: 10.0 M, 13.3 ms, 0.87 %. 230 is a fit of frame times on that scene and card. BMW27 takes 14.2 GB at 4e-5 and was drawn at 4e-4.
- **A budget in place of the price (corrected).** The first report called this "moving the hand-set value". That undersold it: a budget in bytes has a meaning, can be checked, and adapts to scene and card by the same rule, where today a person guesses an inner parameter (BMW27). What stays a choice is the budget itself, which is the user's.
- **Discrete choice (corrected; the first report was wrong here).** One multiplier reaches only solutions on the lower convex hull, and the step between two of them is not one patch: patches of equal material and area change form at the same multiplier, so a budget between two such steps is not reached by a search over the multiplier alone. Ties have to be broken and the rest of the budget dealt out, or the discrete problem solved as such.
- **Budget and edits (corrected).** A rigid edit changes neither area nor material, so a layout chosen at load holds through it. The conflict named in the first report arises only when assets are added or removed (head-room, a share per asset, or a new allocation with its cost).
- **The nominal area.** A factor common to all patches; it cancels when the multiplier comes from a budget.
- **`HOLDS`.** Time is not proportional to the numbers held (594.8 M floats 57.6 ms, 25.3 M 16.0 ms; 11 parts to 5: 17.7 to 16.1 ms; states above 2^29 bytes are not kept between builds). One cost model for memory and time is not supported by the records.
- **The more important point (the reviewer's, and 4.6).** The distortion counts by the patch's area, so small patches may take a poor form while they matter in the image (trim, narrow glossy edges). That the armrest of LR3 is this mechanism alone is not established. The reviewer's structure: least mean error, a bound on the local error, a budget of resources.
- **Verdict.** Partly solved. Building the price from a memory budget is applicable and worth it. Evidence first (D1): whether floats held and peak memory follow one relation in the Dining Room's sweep and BMW27's two points.

### 4.4 B5: chain surfaces

- **Fact.** With a price and chains, every non-diffuse patch on a chain surface (lobe below 22.5 degrees by one probe a surface, or a dielectric) holds one number and answers like a diffuse patch of its mean albedo. Where the receiver's surface is a chain surface, both limits of a link are multiplied by 4. A third loosening is in no document: a surface that holds no direction has an infinite lobe as a sender.
- **Who owns which path.** Source -> chain -> first other surface: the ray records. The camera through a chain surface: its own rays. Light that was scattered once and then meets a chain surface (light -> diffuse -> mirror -> diffuse -> camera): the state, and only with a generator; without one R = S E1 and chain patches send nothing on.
- **What is lost.** On a mirror the direction of arrival and of leaving, and the reflectance at the true angle. On compiled glass the place of leaving is kept, the direction at entry and exit is not. Under the rule of 4.3 a mirror would always hold directions (`strayed` near 1); the exception rests on "nobody reads it", which is an argument about the camera, not about the next surface. The output of an operator that no camera sees is still the input of the next one.
- **Evidence and its reach (as the reviewer words it).** WL158E: in the original Spaceship the exceptions changed the final image of that run little (75 to 99 dB between our own images) and saved about 10 ms (34.8 -> 30.0, 29.5 -> 25.6, 23.9 -> 22.6). No more follows. In the scenes with 12.2 and 17.9 % of such light nothing was measured (WL162: "it was to be measured and was not").
- **A rule by the error at the next receiver.** Needs the light or the arrangement if taken literally, which breaks "area and material alone, once at setup". A bound computed beforehand from the material's operator over all incident directions would not; it may be so cautious that every mirror holds everything. Not designed before the check shows a defect.
- **Check (D2), numbered 165.** Pillars and bright floor; flux alone or the rule of 4.3, `COARSE` 4 or 1, and one arm that holds every direction as the reference among our own; all orders composed (`explicit_total`), so that no generator is in it and its training on `COARSE` = 4 does not confound; the same ownership of paths. Compared: incident light on the receivers behind chain surfaces, their outgoing states, the image in the regions that chain surfaces light and as a whole against path tracing, frame time and peak memory of each change.
- **Rejection of "it does not show".** The finer arm is nearer to the reference, by more than seeds differ, and the difference lies where chain surfaces send their light.
- **Verdict.** Not enough evidence; the first thing to check.

### 4.5 A8: source cache without an environment

- **Fact.** One gate, `FirstHitRenderer._take_sky`, needs a sky, kernel tracing, a source state from points and an environment. Behind it: the sky maps, the light past standing shapes (`StandingLight`), the rays that bring it (`KeptRays`), the kept answer of lobed patches (`Stood`), the source stream, the camera beside the build, the limit of 2^21 points a build, no rays to unread chain patches, the camera reading the maps. Not behind it: the relation sent ahead, the cluster relation, the standing chains and their stream, the kept factors and theirs, the cover test.
- **Is it a need of the mathematics?** No. `light now = light past standing shapes - what moving shapes take` holds for any emitter. `StandingLight` has a branch without a sky, with a test. `KeptRays` is bound to the data of `SkyLight` as written. With an environment the kept light already includes standing area emitters.
- **Without the limit** LR3 asks all 36 x 36 points of 7,152 patches, 9.27 M a build against about 2.1 M.
- **Evidence.** One untracked trial (2026-12-30): `StandingLight` alone switched on, the sofa moving: frame 60.5 -> 47.1 ms, source 34.8 -> 20.4; kept against asked light 0.9997 in all, 0.65 % per patch (noise 0.47 %). What the other 20 ms are is not measured.
- **Against the plan** `ROOM_LIT_BY_LAMPS_FRAME_TIME.md`: its steps 2 and 3 are this. Not in the plan: the point limit, the rays to unread chain patches, reuse of visibility when only the brightness of an emitter changes (today all is asked again), the cost of gathering again when a standing shape begins to move.
- **Four changes of different kinds (the reviewer's correction, taken over).** They are switched on and reported apart:

| change | kind | what has to be checked |
| --- | --- | --- |
| `StandingLight` | reuse of a result | validity of the cache |
| `KeptRays` | visibility asked again only where a moving shape is in the way | shadows and what is uncovered |
| limit of points | another number of samples | variance, and detail within a patch |
| streams | execution | what lies on the longest line |

- **Rejection.** Fidelity: kept light differs from asked light, cell by cell, by more than two askings differ. Time: what is left after the four steps is the asking on the moving shapes' own patches; that is then **the part a cache of standing light cannot take away**, not a proof that it is the least such light can cost (corrected wording).
- **Verdict.** Directly applicable, numbered 166. No new architecture: the dependence is to be put in order.

### 4.6 What the five share

The rule of 4.3, its exception in 4.4 and the limit of a link measure the same thing, flux that lands in a wrong direction bin of the next state; the exceptions of 4.4 touch both at once. That is why 165 varies state and link together.

## 5. The other candidates

### A2 No dense relation matrix

- Right premise: the generator needs `F @ msg(t)` three times and the row sums. `_far` and `_F`, float32 P by P, exist only with a generator and live as long as the relation; `_far` is what lets standing links be kept through an edit.
- Memory by arithmetic: Dining Room 0.135 GB, LR3 0.41, BMW27 2.52, at the limit of 32,768 patches 8.59. Below 7,680 patches the kept c is larger than both.
- Time: the product runs on tensor cores inside a step of 0.7 to 1.5 ms; a sum link by link has the scattered access that lost in WL161A. Tokens depend on the whole scene, so `_far @ msg` cannot be kept between builds.
- The values of F must stay, or the generator's input changes.
- **Verdict.** Worth it for memory and for scenes beyond some 20,000 patches; not for time. Evidence: the share of non-zero entries (D1 on stored records), the storage of a form without the matrix (D2). **Corrected:** an operation count that is no smaller than P^2 does not refute it; equal work with less storage meets the aim.

### A3 Adaptive spatial state

- WL161B made patches finer where trials knew it helps, without a generator, on frame 0: +1.22 dB (floor of 0.5), +1.11 (Dining Room), +0.35 (pillars), +0.03 (original), at 4 samples. In the Dining Room all patches x 0.7 gave nearly the same (39.45 dB, 13.7 ms against 39.59 dB, 14.1 ms). WL129 (adaptive patch fitting) was not adopted. Architecture.md says the present direction is not adaptive resolution.
- **Where spatial detail inside a patch comes from (corrected).** A link has 16 segments, a bin 16 rays, the generator 16 node modes, the source up to 36 x 36 points. The reports concluded "4 x 4 everywhere". That is too strong: segments and rays are numbers of samples, the modes a dimension of a basis whose members are free over the 7 x 7 lattice, and several links may bring different places. What stands is that a bottleneck before the lattice is possible and that a finer lattice cannot bring back what was not supplied. Whether the ends of all links on a receiver are the same 16 cell middles, as one verifier read it, and how their light is spread over the 7 x 7 nodes, I have not read myself.
- A resolution that follows the light changes the layout from frame to frame (kept buffers, batching by form).
- **Verdict.** On hold, the hypothesis kept. First (D2): the effective resolution and where it is lost; and equal-time uniform against chosen refinement on the other scenes. If uniform does as well, it is a question of the patch size.

### A4 The joint of place and direction

- Right: the scene generators' loss sees 64 sums by direction and 25 by place per patch, and the records hold only these two tables. The representation can hold a joint (rank 16 per patch and colour).
- WL140A: the node term "adds nothing beside the two sums and takes three quarters of the time"; its noise was five times its signal at the end. Node errors after the sums-only procedure: LR3 0.033, BMW27 0.453, Spaceship 0.161. "An error of where the light lies inside a patch is mostly gone in the image."
- The learned S E is not read by the camera; it passes one more coupling. The reports concluded that a wrong joint shows only on near receivers. **Corrected:** also where only a part of the sender is seen, where occlusion varies over it, where a narrow lobe sits at one place, or where the response differs within a bin. And if a coupling shows no difference, two readings remain with different meaning for the architecture: the joint does not matter, or the present coupling cannot use it.
- **Diagnosis without training (D2).** Take the explicit outgoing state of the third order, replace it inside each patch by the product of its two marginals, pass both through the same coupling and compare the receivers; the same through a finer, physical coupling:

| canonical coupling | physical coupling | reading |
| --- | --- | --- |
| small | small | the joint matters little there |
| small | large | the present coupling loses it |
| large | large | supervision of the joint gains weight |
| large | small | the coupling may enlarge the error |

- **Verdict.** Not dropped. Direct node supervision is not brought back; the diagnosis decides whether supervision through a coupling (new targets, training) is worth planning.

### A5 Incremental composition

- None of the six conditions the directive names holds. The source side already answers differences (`Stood`). With a generator the latent is one per scene, so every patch's E changes and the second coupling is done in full; a change of the latent costs what the latent costs.
- WL161A built it exact to 8 bits and it was slower (15.95 to 16.04 against 15.55 to 15.61 ms); 1.4 and 0.6 ms were all that could be skipped, before the search.
- **Verdict.** Dropped for the composition. Its valid part is 4.5.

### A6 Execution on the GPU

- Gone already: recording of kernels per launch, host waits (82 to 110 down to 4 a build), read-backs of known sizes, sorted rays and OptiX 8, streams, poses as arrays. WL133 to 135 worked on the stand-alone reader of the H2 time, not on this path (WL135B read by its head only).
- Named as left: host before the first launch 0.6 to 0.9 ms; a build of some 200 launches, with 2 ms idle between some 650 pieces in WL157; two waits for covered points; LR3's update of 9.6 ms, "not looked at yet"; poses compared exactly (a rounding of 1.5e-13 m cost 10 ms); at Full HD 7.2 ms a camera sample against 1.6 of path tracing (pilots in `experiments/camera_sample_cost`, not canonical).
- **Verdict.** Mostly done; the rest is applicable, its size unmeasured on the present code (D2).

### A7 Importance in training

- Right: 95 % of a record's light every step, the rest in 8 groups of weight 8, 4 steps a record, so half of the rest per visit and, in 140E's second stage, no second visit. Equal to the full loss in expectation.
- WL140E excludes the targets' noise (4 to 5 %) and calls the weighting by light "a guess, not tested".
- The errors move against the light (my reading, circumstantial): ship 12.6 / 13.0 / 23.3 %, floor and backdrop 18.7 / 9.4 / 2.7 % in the original, pillar and bright-floor scenes. Images with these weights are 0.93 to 2.25 % off.
- **Corrected.** (1) "Errors of equal size inside the 95 % set would refute coverage and weighting" does not hold: light, material and visibility differ inside the set as well. To be separated: number of direct comparisons, summed weight, light of the target per patch, its noise, kind of material and response, change under edits. (2) "More weight on dim patches turns noise into bias" is wrong as a general statement: a fixed weight on an unbiased target raises the variance of the gradient; a bias needs a weight or normaliser that depends on the noisy target itself, which is what WL140A found for the target-normalised form.
- **Verdict.** Open. Analysis on the held records (D1, data on LabServer69); separating coverage from weighting needs trainings (D4), not now.

### B1 What the rule counts as error

- Two things. The incident light: a worst case or a high quantile over incident directions comes from the same compiled operator without a ray, independent of the scene's light. The area: the distortion is a flux, the image error is per pixel.
- A bound on the local error is one more value, of the kind a user sets. Analytic surfaces already take one form per surface; the same on smooth regions of a mesh needs no constant, costs memory, and is not measured.
- **Verdict.** To be verified with 165. First (D2): the armrest on the present partition; the order of forms by mean and by worst case.

### B4 Partition by an error

- `budget_sizes` already gives sizes from a count. WL129's arm A1 is the proposed greedy split by the spread of position and normal at an equal number of patches: CONTRACT_FAILED, and without the contract clause no improvement on BMW27 or LR3; placing the relation's rays better gained more than the partition. The criterion of `PATCH_PARTITION_PRIOR_WORK_AND_ABLATION.md` section 5 is undecided and would need new lattices, joins and every generator trained again.
- **Verdict.** The greedy geometric form is dropped. Left: one rule for the patch size in all scenes, which is a budget. The partition is the other session's work since 2026-12-30.

### B6 Borders by a projection

- The meetings are found once and kept; only means run per frame, on the read state. WL153's bench: the jump falls (29.2 -> 16.1 -> 13.1 %) while the error against the known light rises with the rounds (28.6, 30.2, 31.6; 29.2 without). The limit is the state of a patch, not the join. A projection can go negative; the present mean cannot.
- **Verdict.** On hold.

### B7 Fixed samples of the relation

- The stochastic side has what was proposed: cells in strata, fields of the sky by expected light with 2 % always asked, a pilot for the chains, 64 passes gathered. The same random numbers at every frame are the owner's decision of 2026-12-30.
- The 16 segments and 16 rays have no random number: a quadrature error that is a function of the poses and never averages out. Filed under noise in `docs/heuristics.md`. Never varied (WL154B). One observation: blotches of 3 to 4 % of the image mean with the contrast turned up.
- With 16 equal samples a visible share of 2 % reads as 0 or 6.25 %; narrow gaps are where this is largest (the reviewer's example; the code divides by the segments that face each other, 16 at most).
- New samples per frame would end the reuse of standing links. Nested samples (16 within 64) keep it; refining only links seen in part misses a link whose 16 segments are all blocked though a narrow way is open, so a geometric bound or a separate test of coverage may be needed.
- **Verdict.** Worth measuring before anything is built (D2): 16 against a finer reference, explicit composition, images without noise.

### B8 Rank and basis

- Responses choose their size from the operator already (singular directions above 1 % of the albedo, forms by tolerances 0.02 to 0.32, Columns or Mirror near 800 numbers). The generator's 128 / 3 / 16 / 24 / 16 are taken from the scalar recipe, without an ablation. WL140A: the best fit of 16 place modes leaves out 0.015 (LR3), 0.055 (Spaceship), 0.134 (BMW27).
- **Corrected.** "An effective rank clearly below 24 shows that 24 is no bottleneck" does not hold: a learned operator uses few modes also when training left some unused, when the targets did not excite them, or when modes collapsed. To be read together: the spectrum of the learned operator, of a P over placements (4.1), of the source moments, of the targets, and the residual of the best basis. Without evidence from the targets the rank is not shown to suffice.
- **Verdict.** With the diagnosis of 4.1.

### C-A Cover test

- Repaired in WL158B (a thing covers only what lies in its box, not what stands in it altogether): sofa covered 48.0 -> 13.9 %, picture 8.16 -> 7.70 %; WL158F: LR3 at rest 3.56 -> 3.39 %. Left: `AROUND` = 2 as the length for things on a wall and slabs, a strip under the seat too bright, open meshes on the older rule, `reach` and `floor` without a sweep.
- **Verdict.** Partly solved. D2: does `AROUND` still change anything under the box rule.

### C-B Smoothing by the noise

- The code is the proposal: `max(0, 1 - far^2 v / square)` for the sky, `1 - threshold^2 noise / signal` for the chains. `far` = 1 is the empirical Wiener factor; 2 and 1.5 count more as noise. A universal threshold would ask for larger multiples and lose real detail.
- **Verdict.** Solved in form; the multiples stay. Missing: a second scene with a sky and one with caustics.

### C-C 1 % and 2 %

- No record derives them from the noise; WL148 checked afterwards on two operators. A cut by a measured noise floor would tie the size of a state to the number of samples of the compilation.
- **Verdict.** Stay. Missing: 0.5 and 2 % beside them.

### C-D Path depth

- The default composition has no number of orders; 16 and 8 belong to targets, references and the diagnostic arm. In `coflo/`: 8 delta events, 8 more through glass, 2 beside a generator, 8 for the camera, 64 inner hits. Roulette exists inside dielectrics, without bias, off by default.
- **Verdict.** Stay. Missing: the share of light beyond the last order for each scene.

### C-E Position in octaves

- Ten octaves are a driver setting; the input is the present world position over the scene's half extent. WL140A: lower error with them at every validation; and "the shortest octave repeats every 1.3 cm in LR3", so small moves give positions never seen; in BMW27 a move of 1 % cost half the car's patches their c and a, none with the octaves held. WL140B: with 1,500 placements that is gone inside the range.
- My arithmetic: in LR3 six of the ten octaves are shorter than twice the spacing of patch centres; BMW27's small parts need all ten. **Corrected:** that the number of octaves follows from the least spacing is a hypothesis; telling patch centres apart and learning a transport function are not the same problem.
- **Candidate** (not tried; next to WL160B, which replaced the whole position): low bands from the present world position, high bands from a position fixed to the object. Its point is to separate what a patch is from where it stands now. BMW27's record for its neighbours (label 13.6 %, relative 9.8, present 6.8) is the risk.
- **Verdict.** Kept as a candidate; needs training (D4). D2 on existing weights: top octaves held, error and share made again.

### C-F Placements

- Uniform boxes per scene (BMW27 x +-1.0, z +-0.6, turn +-25 degrees; Spaceship +-1, rise 0 to 0.6, any turn), 1,500 and 8 held. Outside the error grows (BMW27 11 % at a quarter of the car's length, 35 % at half); trained over the whole floor the present generator is three to four times worse where it was good.
- **Verdict.** The range is the user's to state; wider costs fidelity at equal capacity. Missing: more than one seed, inside and outside apart.

### C-G Reconstructor up to 64 samples

- `MOST` = 64 is the limit of samples for filtering by default; trained up to 4; W x H x spp at most 2^24 for a network by samples; one network file (Dining Room), so every other scene is unfiltered by default.
- **Verdict.** Stays. The point to defend is one network a scene, not 64.

## 6. Every hand-set value by kind

Kinds as the directive numbers them: 1 derived from physics; 2 follows from another discretisation; 3 numerical guard; 4 budget of quality or resources; 5 tolerance with a meaning; 6 chosen by experience; 7 exception for a scene or a material; 8 gone or unused.

| value (section of `docs/heuristics.md`) | now | kind | note |
| --- | --- | --- | --- |
| 3.1 `PRICE` | 4e-5 | 6 | a rate of exchange chosen on one scene; becomes 4 once it is derived from a budget (corrected: the second report had 4) |
| 3.1 `HOLDS` | 230 | 6 | fit of frame times, one scene, one card |
| 3.1 nominal area | least patch size squared | 2 | cancels under a budget |
| 3.1 `STEPS`, `HATS` | 0.02 to 0.32; 1 to 4 | 5, 2 | |
| 3.1 `most` | 800 | 6 | measured crossover near 750 |
| (not listed) `KEPT` | 2^29 bytes | 4 | |
| 3.2 patch size | 0.25 / 0.2 / 0.8 | 4, 7 | no rule for all scenes |
| 3.2 patches a surface | 4,096 / 256 | 4, 7 | missing in the document's "two values differ" |
| 3.3 `AtlasOptions` | 18 numbers, 2 switches | 6 | no ablation |
| 3.3 Lego `min_fraction` | 0.02 | 7 | |
| 3.4 tolerance, token | 0.1 | 6 | no physical meaning; sweep on small rooms |
| 3.4 tolerance, turn | 0.1 (chord) | 5 | |
| 3.5 bins and nodes | 4 x 16; 7 x 7; 5 x 11 | 6 | one value for all scenes; no table of half and twice |
| 3.6 `reach` | 0.03 | 2 | 0.18 of a node spacing |
| 3.6 `AROUND` | 2 | 6 | narrowed by the box rule; the document describes the rule before |
| 3.6 `floor` | 0.15 | 3 | |
| 3.6 `grid`, `scout`, `LIFT` | 48, 12, 1e-3 | 4, 4, 3 | |
| (not listed) directions of the cover test | 16, tilted 35 and 60 degrees | 6 | |
| 3.7 `SMOOTH`, `BEND` | 0.15, 0.6 rad | 6 | |
| 3.7 `TOUCH`, `JOIN_OFFSET` | 0.05, 0.02 | 2 | in node spacings |
| 3.7 `ROUNDS` | 2 | 6 | one bench |
| 3.7 `COVER`, frame tolerance | 0.3, 0.05 | 6 | |
| (not listed) borders and readout | LEAST 0.1, SMALL 0.02, PLACES 32, MANY 32, 1e-3, 1e-6 | 3, 4 | |
| 3.8 `FAR`, chain threshold | 1, 1, 2; 1.5 | 5 | Wiener form |
| 3.8 share of the sun | 0.1 % | 6 | |
| 3.9 `reduce`, `tolerance`, media | 1 %, 2 %; 0.5 %, 0.1 % | 5 | |
| 3.10 sizes of the generator | 128, 3, 16, 24, 16 | 6 | no ablation |
| 3.10 octaves | 10 (drivers) | 6 | |
| 3.11 Adam, clip, warm-up | 1e-3 to 1e-5, 10, 300 | 6 | |
| 3.11 floor of the loss | 0.05 | 3 | |
| 3.11 normaliser | prediction | 6 | with a reason (WL140A) |
| 3.11 `shares` | (0.95, 8) | 6 | with 4 steps a record half the rest per visit |
| 3.11 steps, placements | 6,000 / 1,500 / 4 | 6 | |
| 3.11 range of placements | boxes per scene | 7, 4 | |
| 3.12 orders | 16 / 8 | 7 | protocols, not `coflo_total` |
| 3.12 lengths of chains | 8, +8, 2, 64 | 6 | |
| 3.13 Reconstructor's filter | 3 passes, 5 x 5, 1 / 2 / 4 | 6 | |
| 3.13 `MOST`, `TAUGHT` | 64, 4 | 6 | |
| 3.13 one network a scene | Dining Room only | 7 | |
| 3.14 `COARSE` | 4 | 6, 7 | |
| 3.15 flux alone | no number | 7 | steps over 3.1 |
| 4 source points, passes | 2^21, 36, 16; 64 / 8 | 4 | the limit holds only with maps of the sky |
| 4 rays to the sky | 64, 4, 1; 32 x 16; 4 / 2 | 4 | |
| 4 `open` | 2 % | 3 | keeps the estimate free of bias |
| 4 chain start points | 2^22, 4 | 4 | |
| 4 `COAT`, `CONE` | 2 %, 22.5 degrees | 6 | 22.5 equals the width of an azimuth bin but is written as a constant |
| 4 segments of a link, rays of a bin | 16, 16 | 6 | a bias, filed as noise |
| (not listed) directions of a cluster, patch limit | 16 x 16; 2^15 | 6, 4 | |
| 5 limits of a link and of the camera | one bin | 2 | |
| 5 multiples of the grids | 36, 6, 12 | 2 | |
| 5 guards, sizes of launches | | 3, 4 | |
| (not listed) lattice of media, `BENDS`, `LIT_SHARE` | several | 6 | |
| `small` | gone | 8 | WL160B's scripts no longer run |
| atlas `line_fit` | gone | 8 | WL141B |
| rule of WL149 | gone | 8 | replaced by WL149A's |
| `persistent_generator.py` | a file | 8 | ruled unfit in WL145 |
| generator's `sight` | 0 by default | 8 | the scene weights do not use it |

**Three groups** (the reviewer's, which I take over). Worth an algorithm: `PRICE`, `COARSE`, flux alone on chain surfaces, the patch size per scene, the fixed samples of visibility. Keep and support with evidence: 0.1, 1 % and 2 %, the multiples of the noise, two rounds, the resolutions, the rank, the depth. Keep as stated parameters of user or system: the range of edits, the memory budget, the target frame time, sample budgets, guards, values of the card. Removing constants is not the centre of the work; being able to say why a value is there and what is lost when it is wrong is.

## 7. How the candidates hang together

- **The same thing twice.** A1 and B3 (making c and a); A4 and A7 (what a patch sends to the next surface); A5 and A8 (the valid part of incremental update is the source); A3 and B4 (where resolution goes); B1, B2 and B5 (the exception of 4.4 steps over the rule of 4.3).
- **At odds.** A resolution by the light with "what is fixed at setup comes from the object's own shape". New samples per frame with the same random numbers and with kept links. A criterion of reuse weighted by the light with relighting. A rule by the next receiver's arrangement with a layout made once. A new partition with every trained generator. A cut by measured noise with a layout that can be reproduced. A budget with added or removed assets (not with rigid edits: section 4.3).
- **One step, several answers.** Putting the gate of 4.5 in order frees five things at once. One analysis of existing weights serves A1, B8, A7 and B3. The check of 165 is the missing second scene for 3.14 and 3.15. The armrest on the present partition answers B1, B2 and C10.
- **Kinds of progress, to be reported apart.** Runtime optimisation with the formulation as it is: A6, A8, A2 (memory), A5. Selective update of learned Global factors: A1, B3, C-E. Representation and fidelity: A3, A4, A7, B1, B5, B7, B8. Defence of constants: B2, B4, B6, C-A to C-H. A shorter frame by 4.5 says nothing about the reuse of factors.
- **One principle, "error of transport taken off per cost"?** It fits the directions a state holds, the fineness of links and the spatial resolution: all three can be counted as flux in a wrong cell of the next state, from operators and geometry, without the light. It does not fit the making of factors (no physical unit, must hold for any later light, reaches only light of the third order and more, 0.1 % of BMW27's picture and 12 to 18 % with pillars) nor the dealing of rays (variance averages out, bias does not). Whatever is fixed at setup or kept as a cache can use only errors that do not know the light, so "error in the present image" cannot be the common measure.

## 8. Where code and central documents differ (nothing was corrected in this batch)

Weights as the reviewer set them.

| difference | weight |
| --- | --- |
| Architecture.md, the paragraph on split states: "where the lobe is narrower than a direction bin ... a state holds all direction nodes" and, further on, "the chain surfaces hold the flux alone". By default the second holds | very high |
| Architecture.md and heuristics 3.14 give `COARSE` as the receiver's limit; it also multiplies the sender's, and a surface without directions has an infinite lobe as a sender | high |
| Architecture.md, order of the steps: that source and camera streams exist only with maps of the sky is not said | high |
| "No other surface enters" the rule of 3.1 (Architecture.md, `worth` docstring): the nominal patch is the least patch size of the whole carrier | high |
| heuristics section 4 files the 16 segments and rays under noise; they are a bias. Its limit of 2^21 points holds only with maps | high |
| heuristics 3.10, 3.11 give driver settings (ten octaves, shares, normaliser) as values of `coflo/` | medium |
| heuristics 3.6 describes `AROUND` before WL158B | medium |
| heuristics 3.1 omits that `HOLDS` is charged only above one number; calls the armrest numbers "not in a worklog" (they are in WL158A section 4) | low |
| `standing_light.py` module text: "keeps nothing when an emitter moves"; with maps it keeps the standing emitters' light | low |
| headers of WL161A, 158E, 158F say "not merged"; they are | low |

Five levels that must not be written as one contract (the reviewer's point): the formulation in theory; the representation of the present canonical code; approximations taken for time; exceptions verified under narrow conditions; generalisations not yet verified. The chain-surface paragraph is to be rewritten when 165 has its result, not before.

## 9. What the second revision changed

| where | was | is | raised by |
| --- | --- | --- | --- |
| 4.1 | "c in fact does not change" | E changes little with c held under the tested light | reviewer, answer 1 |
| 4.1 | gain "at most 1.5 ms" | the recorded cost in the scenes measured, no bound | answer 1 |
| 4.1 | one pairwise fit | also the spectrum of stacked a P over placements; a, a P, a P g apart | answer 1 |
| 4.2 | "refuted on small rooms" as a whole | only the choice at an equal number; least number for equal fidelity open | answer 1 |
| 4.2 | rejection "within the tracing's noise" | against full regeneration, where no tracing noise enters | answer 1 |
| 4.3 | a budget "moves the hand-set value" | a real gain: has a meaning, can be checked | answer 1 |
| 4.3 | "the miss is one step of one patch" | wrong: equal patches change together; ties and the rest of the budget need handling | answer 1 |
| 4.3 | budget and stable layout "cannot both be had" | conflict only at added or removed assets | answer 1 |
| 4.3, B1 | the armrest "is" the area term | not established | answers 1, 2 |
| 4.4 | four arms | a fifth that holds every direction; list of what is compared; the claim of WL158E narrowed | answer 1 |
| 4.4 | a rule by the next receiver "of little use" | a bound from the operator alone is possible; not designed before a defect is shown | answer 1 |
| 4.5 | one chain of steps | four changes of different kinds, reported apart | answer 1 |
| 4.5 | rest = "cost of light transport itself" | rest a cache of standing light cannot take away | answer 1 |
| A2 | rejected if the work is not below P^2 | that does not refute the aim of memory | answer 2 |
| A3 | "all suppliers are 4 x 4" | a bottleneck is possible; samples and basis are different things | answer 2 |
| A4 | "only near receivers" | four more conditions; two readings of "no difference"; physical coupling beside | answer 2 |
| A7 | rejection by the 95 % set | withdrawn; variables to separate | answer 2 |
| A7 | "weight on dim patches makes bias" | variance; bias only with weights that depend on the noisy target | answer 2 |
| B7 | refine links seen in part | such a rule misses links with all 16 blocked | answer 2 |
| B8 | rejection by a low effective rank | withdrawn; what has to be read together | answer 2 |
| C-E | octaves "can be derived" from the spacing | a hypothesis | answer 2 |
| 6 | `PRICE` kind 4 | kind 6 as it stands | answer 2 |

Not changed, where the reviewer and I agree: A5, B4 and B6 dropped or on hold; 0.1 stays; A8 and B5 first.

## 10. Diagnoses that are open, by what they need

| what | class | serves |
| --- | --- | --- |
| chain surfaces, five arms, pillars and bright floor (165) | D2 | B5, B1, 3.14, 3.15 |
| source cache without an environment, four changes apart (166) | D2, code | A8, A6 |
| subspaces and spectra of the factors on existing weights | D1 / D2 | A1, B8, A7, B3 |
| all anew / present rule / oracle on BMW27 or LR3 | D2 | B3 |
| armrest on the present partition; forms by mean and worst case | D2 | B1, B2, C10 |
| floats against memory across scenes | D1 | B2 |
| marginals kept, joint removed, through two couplings | D2 | A4, A7 |
| 16 samples against a finer reference | D2, constants | B7 |
| uniform against chosen refinement at equal time; effective resolution | D2 | A3, B4 |
| non-zero share of F; storage without the matrix | D1, D2 | A2 |
| LR3's update step; idle time between launches | D2 | A6 |
| ship's error by the variables of A7 | D1 (LabServer69) | A7 |
| needing training or new targets: A1 itself, A3, what A4 and A7 would change, B8's rank, C-E, C-F, C-G | D3, D4 | not now |

## 11. Limits

- Nothing was run. Numbers are those of the records; where a record's raw data is gone they rest on its text.
- Not read, or read in part: WL133 to 135 (135B's head), WL129 (verdict table), worklogs 151, 146H, 148C; kernels only at the places quoted; the weights' configurations were not opened.
- The inventory of values that `docs/heuristics.md` does not list covers the files the verifiers read and is not complete.
- My arithmetic, not records: the memory of the two matrices, the periods of the octaves, the comparison with a universal threshold.
- The external reviewer judged from the two reports and earlier knowledge of the code, without a new reading of the repository.
