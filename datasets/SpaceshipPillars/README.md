# The Spaceship among pillars

Copies of `../Spaceship/scene.xml` (Benedikt Bitterli's rendering resources, CC0; see `../Spaceship/LICENSE.txt`) with more indirect light, chosen by the owner on 2026-12-30 (ReST-GI). Nothing of the original is changed; the meshes are read from there.

- `scene_pillars.xml`: a ring of 16 pillars, boxes of 0.9 x 4.4 x 0.45 at 4.5 from the middle, each with a broad side to the ship, their colours all hues around the ring. Of the light in the picture 12.2 % was scattered twice and more (the original 1.4 %; glass and polished metal count as mirrors; path tracing).
- `scene_pillars_floor.xml`: the same with floor and backdrop of reflectance 0.5 in place of 0.1: 17.9 %.

The shares were found by path tracing before any other method was run on these scenes.
