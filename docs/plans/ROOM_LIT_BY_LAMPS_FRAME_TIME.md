# The frame time of a room lit by lamps alone (Living Room 3)

Status: **plan, not started.** Written 2027-01-01 on the owner's order ("일단 lr3 최적화도 할 일 문서에 추가해둬"). Nothing here is built, frozen or adopted, and no default changes by it. The frame as it is: [Architecture](../Architecture.md), `coflo/rendering/first_hit.py`.

## 1. The question

Living Room 3 (LR3) takes three to five times as long a frame as the other scenes, although it has fewer patches than two of them. RTX 5080, objects in motion, sealed conditions of worklog 163, 4 samples a pixel, through OptiX, whose 1.3 ms are not counted here:

| | patches | generator, ms | no generator, ms | environment |
| --- | --- | --- | --- | --- |
| Dining Room, 512 x 512 | 4,107 | 14.0 | 10.3 | map with a sun |
| Spaceship, 640 x 360 | 4,516 | 18.3 | 13.5 | one colour, and lamps |
| Spaceship among pillars, 640 x 360 | 8,228 | 23.5 | 17.1 | one colour, and lamps |
| **LR3, 640 x 360** | 7,152 | **73.3** | **55.4** | **none; one round lamp of 3,968 triangles** |

**Aim:** a frame of LR3 in the range of the other scenes, with the same image.

## 2. What is known

- **It is the build of the state, not the image.** From 1 to 16 samples the frame grows from 72 to 78 ms.
- **It is not the number of patches:** the scene among pillars has more.
- **The light of the sources is the largest step.** One trial (section 3, step 2) took the frame apart with one object moving, 4 samples, generator, the build and the image one after the other, 60.5 ms: source state 34.8, relation (`coupling`) 6.7, update 6.9, generator 4.5, responses 2.6, all else 5.0. The 73 ms of the table, with every group moving, have not been taken apart yet.
- **Without the generator the frame is about 18 ms shorter** (8 samples: 74.8 with it, 57.0 without), against 4 to 6 ms in the other scenes. The step of the generator itself took 4.5 ms in that trial, so the rest is probably time that other steps take longer when there is one (candidates: the source state gathers the moments of the light too, responses and relation run once more). Not confirmed.
- **Three economies are off without an environment**, because `FirstHitRenderer._take_sky` makes the maps of the sky only for a scene that has one:
  1. `coflo.transport.standing_light`: light that comes straight from the sources past the shapes that stand is gathered once and kept. In LR3 the source state asks all of it again at every build.
  2. `coflo.transport.kept_rays`: the quick way to ask what moving shapes take of the light that is kept. `serves()` wants both the maps and the standing light.
  3. Steps beside each other (worklog 161A): in `_update` the source state and the camera's rays go beside the build only where `points.sky` is there. The chains go in a line of their own with or without it.

## 3. What to do, in this order

1. **Measure** where the 73 ms go, with all groups moving and with one alone, with and without the generator side by side. Steps are timed by `update()` without a view, where they do not overlap; the frame by `update(view=)`. (Script ready; to be run when the card is free, and section 2 brought up to date.)
2. **Keep the light of lamps past the standing shapes** in scenes without an environment. A trial by the session "Canonical CoFLO" (2026-12-30, coflo/ at 422d9d56; script and log under `C:/Projects/ReST-GI_wt144/results/position_free/`, `now/experiments/coflo140c/source_time.py` and `out/source_time.log`, not in git) switched it on by hand, without maps of the sky: sofa moving 60.5 -> 47.1 ms (source state 34.8 -> 20.4), table turning 60.9 -> 46.1 ms. Light kept over light asked anew: .9997 in all, .65 % by patch (noise of asking anew: .47 %). To be settled:
   - what is left of the source state, 20 ms: what the moving shapes take is asked for every standing patch, since the list of patches that ever had light (`standing.lit`) is made only with the maps; and the patches of the moving object ask all their light. The shares are not known;
   - `kept_rays` for scenes without the maps;
   - an edited lamp makes the scene for kernels anew and calls `_take_sky` again: what switches the keeping on has to be in that path;
   - only sums by patch were compared; cells within a patch that lie in shadow were not looked at.
3. **Let source state and camera go beside the build** also without maps of the sky. By the code the camera then needs the poses and the chains only, not the source state. Not tried.
4. **The generator's share:** find where the other 13 ms go.

Each step has to leave the image as it is: the same light on the patches within the noise of the gathering, checked against traced light, and the pictures of the other scenes unchanged.

## 4. Risks and open points

- Light that is kept must not lag behind a change (owner: refused). Without the maps nothing is kept while a lamp moves (`StandingLight.follow` leaves): no lag, and no gain either. What moving shapes take of it has to be asked at every build, as in the scenes with an environment.
- Rooms with several lamps, and lamps that move, are not in LR3. A rule made on this scene alone may not hold there.
- LR3 has no Reconstructor. Its picture at a given time is therefore not comparable with the other scenes until one is trained.
- Who builds it: the renderer belongs to the session "WL132 unified ECRO framework integration"; its owner has told it to begin nothing for now.
