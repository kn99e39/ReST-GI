"""Material families: descriptor spaces and their physical reference responses.

A family names a descriptor layout, its normalisation for the compiler, the ranges it is trained over, and the
physical BSDF that defines its response (Mitsuba, reference-side). The learned response of a descriptor is produced by
the family's compiler (coflo.materials.compiler) as an ER closure; the scene-level transport does not depend on the
family.

Families:
  diffuse          descriptor (r, g, b) reflectance                    Mitsuba diffuse
  rough_conductor  descriptor (alpha, r, g, b): isotropic GGX roughness and specular reflectance, no Fresnel
                   ('material': 'none', the conductor of the WL138 area-light floor)  Mitsuba roughconductor
"""

import math

import numpy as np


class Family:
    name = ""
    dim = 0
    arm = "C0"

    def normalise(self, d):
        """Descriptors [n, dim] -> compiler input in [-1, 1]."""
        raise NotImplementedError

    def sample(self, n, rng):
        """n descriptors drawn from the family's training distribution."""
        raise NotImplementedError

    def bsdf_dict(self, d):
        raise NotImplementedError

    def parameters(self, d):
        """Mitsuba parameter values of descriptor d (keys of mi.traverse of the BSDF)."""
        raise NotImplementedError


class Diffuse(Family):
    name, dim = "diffuse", 3
    LO, HI = 0.02, 0.98

    def normalise(self, d):
        d = np.asarray(d, np.float64)
        return 2 * (d - self.LO) / (self.HI - self.LO) - 1

    def sample(self, n, rng):
        return rng.uniform(self.LO, self.HI, (n, 3))

    def bsdf_dict(self, d):
        return {"type": "diffuse", "reflectance": {"type": "rgb", "value": [float(x) for x in d]}}

    def parameters(self, d):
        return {"reflectance.value": [float(x) for x in d]}


class RoughConductor(Family):
    name, dim = "rough_conductor", 4
    ALPHA = (0.01, 0.6)
    SPEC = (0.05, 1.0)

    def normalise(self, d):
        d = np.asarray(d, np.float64)
        la = (np.log(d[:, :1]) - math.log(self.ALPHA[0])) / (math.log(self.ALPHA[1]) - math.log(self.ALPHA[0]))
        sp = (d[:, 1:] - self.SPEC[0]) / (self.SPEC[1] - self.SPEC[0])
        return 2 * np.concatenate([la, sp], 1) - 1

    def sample(self, n, rng):
        a = np.exp(rng.uniform(math.log(self.ALPHA[0]), math.log(self.ALPHA[1]), (n, 1)))
        return np.concatenate([a, rng.uniform(*self.SPEC, (n, 3))], 1)

    def bsdf_dict(self, d):
        return {"type": "roughconductor", "distribution": "ggx", "alpha": float(d[0]), "material": "none",
                "specular_reflectance": {"type": "rgb", "value": [float(x) for x in d[1:]]}}

    def parameters(self, d):
        return {"alpha.value": float(d[0]), "specular_reflectance.value": [float(x) for x in d[1:]]}


FAMILIES = {f.name: f for f in (Diffuse(), RoughConductor())}
