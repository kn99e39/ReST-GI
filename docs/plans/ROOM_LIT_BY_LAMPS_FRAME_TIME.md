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
- **The generator takes about 18 ms of it** (8 samples: 74.8 with it, 57.0 without), against 4 to 6 ms in the other scenes. Why it takes so much more here is not known.
- **Two economies are off without an environment.** `FirstHitRenderer._take_sky` makes the maps of the sky only for a scene that has one, and two things hang on them:
  1. `coflo.transport.standing_light`: light that comes straight from the sources past the shapes that stand is gathered once and kept. In LR3 the source state asks all of it again at every build.
  2. The steps beside each other (worklog 161A): in `_update` the source state and the camera's rays go beside the build only where `points.sky` is there. In LR3 they go one after the other.

## 3. What to do, in this order

1. **Measure** where the 73 ms go, step by step, with all groups moving and with one alone. Section 2 names what is off; how much each part costs is not measured. (Script ready; to be run when the card is free, and this section brought up to date.)
2. **Keep the light of lamps past the standing shapes** in scenes without an environment. A trial of 2026-12 by the session that trains the scenes is said to have taken LR3 from 60.5 to 47.1 ms (known from the renderer session's list of open work; no worklog of it was found). To be settled: it needs maps of the lamps' light or a source state alone; what a moving or edited lamp does to it.
3. **Let source state and camera go beside the build** also without maps of the sky.
4. **The generator's share:** find why it is three times that of the other scenes.

Each step has to leave the image as it is: the same light on the patches within the noise of the gathering, checked against traced light, and the pictures of the other scenes unchanged.

## 4. Risks and open points

- Light that is kept must not lag behind a change (owner: refused). What moving shapes take of it has to be asked at every build, as in the scenes with an environment.
- Rooms with several lamps, and lamps that move, are not in LR3. A rule made on this scene alone may not hold there.
- LR3 has no Reconstructor. Its picture at a given time is therefore not comparable with the other scenes until one is trained.
- Who builds it: the renderer belongs to the session "WL132 unified ECRO framework integration"; its owner has told it to begin nothing for now.
