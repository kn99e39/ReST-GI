# The frame time of a room lit by lamps alone (Living Room 3)

Status: **plan, not started.** Written 2027-01-01 on the owner's order ("일단 lr3 최적화도 할 일 문서에 추가해둬"). Nothing here is built, frozen or adopted, and no default changes by it. The frame as it is: [Architecture](../Architecture.md), `coflo/rendering/first_hit.py`.

## 1. The question

Living Room 3 (LR3) takes three to five times as long a frame as the other scenes, although it has fewer patches than two of them. RTX 5080, objects in motion, sealed conditions of worklog 163, 4 samples a pixel, through OptiX, whose 1.3 ms are not counted here:

| | patches | generator, ms | no generator, ms | environment |
| --- | --- | --- | --- | --- |
| Dining Room, 512 x 512 | 4,107 | 14.0 | 10.3 | map with a sun |
| Spaceship, 640 x 360 | 4,516 | 18.3 | 13.5 | one colour, and lamps |
| Spaceship among pillars, 640 x 360 | 8,228 | 23.5 | 17.1 | one colour, and lamps |
| **LR3, 640 x 360** | 7,152 | **62.8** | **50.6** | **none; one round lamp of 3,968 triangles** |

**Aim:** a frame of LR3 in the range of the other scenes, with the same image.

## 2. What is known

- **It is the build of the state, not the image.** From 1 to 16 samples the frame grows from 61 to 68 ms.
- **It is not the number of patches:** the scene among pillars has more.
- **The light of the sources is more than half of the build.** Measured on 2027-01-01, RTX 5080, alone on the card, 4 samples, medians of 50 frames of the development motion; steps by `update()` without a view, one after the other, on the scene of worklog 163 (shelf 1 mm off the wall), all groups moving:

  | ms | LR3, generator | LR3, no generator | Dining Room, generator |
  | --- | --- | --- | --- |
  | source state (`source`) | **35.6** | 32.8 | 1.8 |
  | poses, scene for kernels, relation's rays (`update`) | 9.6 | 9.6 | 3.3 |
  | relation (`coupling`) | 7.9 | 3.6 | 3.9 |
  | responses | 3.4 | 1.2 | 0.9 |
  | generator | 1.5 | - | 0.7 |
  | geometry, chains, assembling | 2.3 | 1.5 | 1.4 |
  | build, by the clock | 60.0 | 48.2 | 12.2 |
  | image | 2.7 | 2.6 | 3.0 |
  | frame by `update(view=)` | 62.6 | 50.7 | 13.6 |

  Things are moved by `place(.., mitsuba=False)`; moving Mitsuba's scene along, which this renderer does not need, takes 7.7 ms more.
- **It hardly matters how much moves:** the picture alone takes 58.1 ms of build, the sofa alone 59.3, all groups 60.0. The source state takes 35.6 ms in all three.
- **The generator itself is not what is slow.** With it the build takes 12 ms longer, of which its own step is 1.5; relation 4.3, source state 2.8, responses 2.2 and geometry 0.8 take longer when there is one.
- **A thing that stands must be given exactly the pose it has.** Poses are compared exactly (`surfaces.py`, `move`), and a shape that has moved once is taken for one that moves from then on (`scene_kernel.py`, `loose`, by design). A rounding of 1.5e-13 m in the pose of the standing vase cost 10 ms a frame (update, responses and chains 5 ms each when measured by themselves) and brought the free memory below 3 GB, where memory is given back at every build.
- **Three economies are off without an environment**, because `FirstHitRenderer._take_sky` makes the maps of the sky only for a scene that has one:
  1. `coflo.transport.standing_light`: light that comes straight from the sources past the shapes that stand is gathered once and kept. In LR3 the source state asks all of it again at every build.
  2. `coflo.transport.kept_rays`: the quick way to ask what moving shapes take of the light that is kept. `serves()` wants both the maps and the standing light.
  3. Steps beside each other (worklog 161A): in `_update` the source state and the camera's rays go beside the build only where `points.sky` is there. The chains go in a line of their own with or without it.

## 3. What to do, in this order

1. **Measure** where the time goes: done, section 2.
2. **Keep the light of lamps past the standing shapes** in scenes without an environment. A trial by the session "Canonical CoFLO" (2026-12-30, coflo/ at 422d9d56; script and log under `C:/Projects/ReST-GI_wt144/results/position_free/`, `now/experiments/coflo140c/source_time.py` and `out/source_time.log`, not in git) switched it on by hand, without maps of the sky: sofa moving 60.5 -> 47.1 ms (source state 34.8 -> 20.4), table turning 60.9 -> 46.1 ms. Light kept over light asked anew: .9997 in all, .65 % by patch (noise of asking anew: .47 %). To be settled:
   - what is left of the source state, 20 ms: what the moving shapes take is asked for every standing patch, since the list of patches that ever had light (`standing.lit`) is made only with the maps; and the patches of the moving object ask all their light. The shares are not known;
   - `kept_rays` for scenes without the maps;
   - an edited lamp makes the scene for kernels anew and calls `_take_sky` again: what switches the keeping on has to be in that path;
   - only sums by patch were compared; cells within a patch that lie in shadow were not looked at.
3. **Let source state and camera go beside the build** also without maps of the sky. By the code the camera then needs the poses and the chains only, not the source state. Not tried.
4. **What the steps do more with a generator:** relation 4.3 ms, source state 2.8, responses 2.2.
5. **`update`, 9.6 ms** against 3.3 in the Dining Room: not looked at yet.

Each step has to leave the image as it is: the same light on the patches within the noise of the gathering, checked against traced light, and the pictures of the other scenes unchanged.

## 4. Risks and open points

- Light that is kept must not lag behind a change (owner: refused). Without the maps nothing is kept while a lamp moves (`StandingLight.follow` leaves): no lag, and no gain either. What moving shapes take of it has to be asked at every build, as in the scenes with an environment.
- Rooms with several lamps, and lamps that move, are not in LR3. A rule made on this scene alone may not hold there.
- LR3 has no Reconstructor and gets none for now (owner, 2027-01-01): ours goes through OptiX there. Its picture at a given time is therefore not comparable with that of the other scenes.
- Who builds it: the renderer belongs to the session "WL132 unified ECRO framework integration"; its owner has told it to begin nothing for now.
