# The frame time of a room lit by lamps alone (Living Room 3)

Status: **the light of the lamp is kept since worklog 166 (2027-01-02); what is left below is a plan, not started.** Written 2027-01-01 on the owner's order ("일단 lr3 최적화도 할 일 문서에 추가해둬"). The frame as it is: [Architecture](../Architecture.md), `coflo/rendering/first_hit.py`.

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

- **The light of the sources was more than half of the build**, and is no longer. A scene without an environment asked every point of every patch for the lamp's light at every build, because all that keeps this light was switched on only together with the maps of the sky. Since worklog 166 such a scene has its light in two parts with a sky that sends nothing, and the light past the standing shapes, the rays that bring it, a build's share of the points and the steps beside each other are there as under a sky. RTX 5080, alone on the card, 4 samples, medians of 26 frames, the sofa moving, the scene of worklog 163 (shelf 1 mm off the wall), steps by `update()` without a view, one after the other:

  | ms | before | now |
  | --- | --- | --- |
  | source state (`source`) | 35.5 | **2.4** |
  | poses, scene for kernels, relation's rays (`update`) | 7.2 | 6.1 |
  | relation (`coupling`) | 7.6 | 8.1 |
  | responses | 3.2 | 2.6 |
  | generator | 1.5 | 1.5 |
  | geometry, chains, assembling | 2.1 | 2.7 |
  | frame: place, update, image | 59.0 | **25.8** |
  | frame by `update(view=)` | 59.3 | 25.4 |

  With the table turning it is the same (59.1 -> 25.7 ms). The state is an estimate of the same light (worklog 166, section 3); the images without noise agree to 74 dB, where two askings agree to 78.
- **It is the build of the state, not the image.** From 1 to 16 samples the frame grew from 61 to 68 ms before.
- **It is not the number of patches:** the Spaceship among pillars has more (8,228 against 7,152) and takes 22.5 ms.
- **The generator itself is not what is slow.** Its own step is 1.5 ms. Measured before worklog 166, the build took 12 ms longer with it: relation 4.3, source state 2.8, responses 2.2 and geometry 0.8 take longer when there is one.
- **A thing that stands must be given exactly the pose it has.** Poses are compared exactly (`surfaces.py`, `move`), and a shape that has moved once is taken for one that moves from then on (`scene_kernel.py`, `loose`, by design). A rounding of 1.5e-13 m in the pose of the standing vase cost 10 ms a frame (update, responses and chains 5 ms each when measured by themselves) and brought the free memory below 3 GB, where memory is given back at every build.
- Things are moved by `place(.., mitsuba=False)`; moving Mitsuba's scene along, which this renderer does not need, takes 7.7 ms more.

## 3. What is left, in no order

1. **The relation, 8.1 ms**, is now the largest step; 3.6 without a generator.
2. **`update`, 6.1 ms** against 3.3 in the Dining Room: not looked at yet.
3. **What the steps do more with a generator:** relation 4.3 ms, responses 2.2 (measured before worklog 166).
4. **A build's share of the points** asks the same cells at every build. On the patches of a moving thing the flux is then off by a fixed 0.6 % (0.1 % with every cell, at 29.0 in place of 25.8 ms a frame); the image does not show it. It stays (owner, 2027-01-02: where the image does not show a difference, the frame time decides).
5. **Steps beside each other bring 0.4 ms here**, 1.3 in the Dining Room: the source state that went beside the build is short now.

Each step has to leave the image as it is: the same light on the patches within the noise of the gathering, and the pictures of the other scenes unchanged.

## 4. Risks and open points

- Light that is kept must not lag behind a change (owner: refused). What moving shapes take of it is asked at every build, as in the scenes with an environment; the light of an emitter that moves is asked anew at every build.
- Rooms with several lamps, and lamps that move, are not in LR3. They are covered by tests on a small scene (`tests/test_coflo_sky_map.py`), not by a measured room.
- LR3 has no Reconstructor and gets none for now (owner, 2027-01-01): ours goes through OptiX there. Its picture at a given time is therefore not comparable with that of the other scenes.
