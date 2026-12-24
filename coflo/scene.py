"""Scene adapter contract consumed by the canonical framework.

A scene adapter binds one unchanged original scene to the framework. Experiments implement it (scene
configuration); the framework never builds scenes itself. Required members:

  scene           mitsuba.Scene with the original geometry, BSDFs, emitters (area emitters on any shapes and a
                  constant environment emitter) and sensor
  specs           list[coflo.geometry.surfaces.SurfaceSpec], one per transport surface, in carrier order. A
                  surface declared two_sided scatters on the side it is hit from (coflo.physical.tracing.facing)
  shape_index(si) UInt32 spec index of each hit (len(specs) for shapes outside the carrier)
  bind(si, active) physical surface response at the hits, in the local shading frame, with
                  sample(wi, u1, u2, active, importance) -> (wo, pdf, weight = f cos / pdf, valid) and
                  eval(wi, wo, active, importance) -> f(wi, wo) cos(theta_o)
                  and optionally delta(active) -> hits whose whole response is a delta distribution in direction
                  (the first-hit readout continues the camera path there; absent: no such hits)
  spots           tuple of point / spot lights not in the Mitsuba scene: dict(pos, rgb [W/sr], axis,
                  cos_cutoff); a cutoff below -1 marks an isotropic point light
  medium          None, or the homogeneous index-matched medium domain: dict(shape_id, center, radius,
                  sigma, albedo, max_collisions) (its physical walk is reference-side only)
  resolution      camera resolution: the edge of a square film, or (width, height)
  rays(seed, spp) (Ray3f, UInt32 pixel index) camera rays, spp per pixel; pixel = y * width + x
  pinhole()       (origin, forward, right * sx, up * sy): direction ~ forward + x right + y up
  reseed(value)   advances the per-pass seed of stochastic material plugins (no-op otherwise)
"""

from typing import Protocol


class SceneAdapter(Protocol):
    scene: object
    specs: list
    spots: tuple
    medium: object
    resolution: object

    def shape_index(self, si): ...

    def bind(self, si, active): ...

    def rays(self, seed, spp): ...

    def pinhole(self): ...

    def reseed(self, value): ...
