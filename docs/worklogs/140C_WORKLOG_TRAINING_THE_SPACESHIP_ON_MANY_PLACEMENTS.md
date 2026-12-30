# 140C — Training the Spaceship on many placements

Follow-up of 140A (training in the mesh scenes) and [140B](140B_WORKLOG_MOVED_OBJECTS_IN_THE_FAST_PATH_AND_TRAINING_ON_MANY_PLACEMENTS.md) (many placements). [160](160_WORKLOG_A_GLOBAL_GENERATOR_THAT_READS_NO_POSITION.md), whose first section says how the records were divided, uses the same light. Section 5.14 keeps the number of the draft.

## 1. The light of the training

### 5.14 The Spaceship's light

Order of the owner (2026-12-30 about 00:20). Partition of WL158 (4,551 patches), canopy in the transport, the ship as one body: shifts of +-1 in x and z, rise 0 to .6, any turn (WL158's motion, rise .3 and 30 degrees, lies inside); 1,500 placements (seed 1601), 16 held (1602).

- *Teaching by composition* as in the Dining Room (5.4) takes .35 s a placement, but **is not what a generator here has to hold**: against 2 x 32 launches of packets the surfaces of the ship are 102 % off per patch (light 1.6 times the traced). (First try without the canopy's response, my mistake: canopy 98 %.) I first took this for
  an error of the runtime's states; the other session showed that it is not. 57 of the 87 surfaces are chain surfaces (lobes narrower than a direction bin, and the canopy): the camera goes on there and never reads their states. Apart from them the composition is right (`offchain.py`, two placements): ship 1.02 and 1.01 of the traced
  light, 13.0 and 14.6 % per patch at a noise of 7 to 10 %; chain surfaces 1.71 and 1.72, 122 and 114 %; stand 1.03 and .99, 31.5 and 23.9 %, nearly all of it on two patches that get light by way of such surfaces.
- *Packets as they are launched* mostly miss the ship: 32 launches of 4 M packets, 70 s, noise 10.8 % per patch of the ship.
- *Packets aimed at the ship* (`aimed.py`): the light is traced in two parts that add up to all of it, the packets whose first ray passes a ball of radius 3 around the ship, 24 launches gone through for them, and the others. 3.4 s + 2.5 s beside two trainings, noise 15.5 % for the ship, 2.0 % for the stand; light over that of the
  plain launch .99, 1.01, 1.02. This is what the training gets (chain27, after a check of the two parts on e_1 and e_2, `exact.py`).

The aimed launch was checked first (`exact.py`, one placement, two seeds): e_1 and e_2 on the stand .9996 to .9999 of the plain launch, on the ship .96 to 1.00 at a noise of 13 to 34 % per patch, on the canopy .94 to 1.02.

## 2. The weights of the present kind

Owner, 2026-12-30 about 13:20: "그래 일단 spaceship부터 먼저 해서 넘겨줘." (the structure of 160 waits for the owner's thoughts). Trained on LabServer69, 13:19 to 13:29 by its clock, chain31: `train_ship.py --kind plain`, 6,000 steps, four a record, 1,500 placements (seed 1601), weights' seed 1, code `8cd6aad7`. The merged canonical
code (`f03698fa`, then `3660db4a`) has the same `coflo/` and `tests/` to the last byte. The generator's inputs at four placements equal those of `422d9d56`, on which the trials of 160 ran, to 1e-7.

File: `results/coflo140c/spaceship/generator.pt`, sha256 `33806fbb3abf452cb46a6086eae627205170bdb6f60d14460cb68cd786ae4298`; `coflo.training.global_training.load` opens it as a `GlobalGenerator` (894,657 parameters). Light at 16 placements not trained on, two halves of packets, per patch: surfaces that the camera reads 11.7 %, chain
surfaces 15.3, canopy 6.2, stand 18.8, light in all 1.013. The trial weights with the same settings gave 43.30 dB without noise and 37 ms a frame (160, 5.18); these weights have not been rendered yet. Handed to the session of WL158 / 159 at 13:44.

## 3. The atlas's exceptions in the partition

Owner, about 13:32, after Lego (WL159, section 5): are the exceptions that I put into the partition rule at work in the Spaceship too? They are. `AtlasOptions.line_piece` = 1 (a smooth piece of surface below one patch area is not cut) and `line_edge` = 1 (a triangle with an edge longer than a patch is not split) came with `3dcdd7bc`
(141A); where they hold, the lines between charts follow the edges of the mesh, which the owner had asked not to have.

`meshlines.py`: lengths of the lines between charts on smooth surface, in the rest frame.

| scene (kept carrier) | along mesh edges: line_piece / line_edge / another reason | through triangles | patches beside lines of line_piece | meshes |
| --- | --- | --- | --- | --- |
| Spaceship, budget 256 | 147.4 / 0 / 66.4 | 109.2 | 983 of 4,551 | 63 of 86 |
| LR3 | 25.2 / 30.5 / 60.7 | 98.6 | 127 of 7,052 | 3 of 24 |
| BMW27 | 140.6 / 75.8 / 67.7 | 542.4 | 1,914 of 17,797 | 103 of 133 |

"Another reason" was not looked into. The Spaceship cut again with `line_piece` = 0 (`cuts.py`, 50 s): 3,938 patches on the meshes in place of 3,973. As the camera sees it at the loaded pose, through the canopy, 1280 x 720: on chain surfaces, whose states the camera does not read, 5,583 of 140,959 pixels (4.0 %) are in another patch
(3,778 of them on RoughSteel_0004, the rings of the nozzles: saw-toothed lines now, even ones without the exception); on the surfaces that it reads 251 of 431,444 (.06 %). Fan-shaped pieces as on Lego's studs are on the plates before the engines. What it is worth in a picture has not been measured.

A change of the rule changes the patches: the traced light, the canopy's compiled response and the weights would have to be made again (Spaceship: about an hour).

**Note, 2026-12-30, 17:40.** The numbers of teaching by composition in the Spaceship (first point of the list above: 102 % off, 1.6 times the traced light) were taken with the defect that the correction at the end of worklog 160 describes, which takes light away. That way was left for the traced light, so no weights of this worklog are concerned.
