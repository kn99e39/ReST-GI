"""Learned intrinsic surface actions for the WL130 position/direction state."""

import math

import drjit as dr
import mitsuba as mi
import numpy as np

from material130 import CoatingResponse, zonal_coordinates


def plane_normal(active, v):
    return dr.select(active, v, mi.Vector3f(0, 0, 1))


def coating_coordinates(wi, wo, alpha):
    h, d, p = zonal_coordinates(wi, wo)
    theta = dr.sqr(h)*(math.pi/2)
    stretched = dr.atan2(dr.sin(theta), alpha*dr.cos(theta))
    return stretched*(2/math.pi), d, p


class CoatingKernel(CoatingResponse):
    """Descriptor-decoded slab/conductor response with an analytic outer port."""

    def __init__(self, coefficients, descriptor):
        super().__init__(coefficients, descriptor[0], descriptor[1], descriptor[9])
        self.warp_alpha = float(min(1., descriptor[1]*descriptor[9]))

    def residual(self, wi, wo):
        return lookup_rgb(self.values, self.extent, coating_coordinates(wi, wo, self.warp_alpha))

    def eval_pdf(self, wi, wo, active):
        return self.eval(wi, wo, active), self.pdf(wi, wo, active)


def lookup_rgb(values, extent, coordinates):
    xyz = [dr.clamp(u, 0., 1.)*(n-1) for u, n in zip(coordinates, extent)]
    base = [dr.minimum(mi.UInt32(x), n-2) for x, n in zip(xyz, extent)]
    t = [x-mi.Float(b) for x, b in zip(xyz, base)]
    ny, nz = extent[1:]
    answer = mi.Color3f(0)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                address = ((base[0]+i)*ny*nz + (base[1]+j)*nz + base[2]+k)*3
                w = ((t[0] if i else 1-t[0])*(t[1] if j else 1-t[1])*(t[2] if k else 1-t[2]))
                answer += w*mi.Color3f(*(dr.gather(mi.Float, values, address+c) for c in range(3)))
    return answer


class VisibilityKernel:
    """Directional masking action learned on normalized incident/outgoing cosines."""

    def __init__(self, coefficients):
        self.n = coefficients.shape[0]
        self.values = mi.Float(np.ascontiguousarray(coefficients, dtype=np.float32).ravel())

    def __call__(self, a, b):
        n = self.n
        x, y = [dr.clamp(v, 0, 1)*(n-1) for v in (a, b)]
        ix, iy = [dr.minimum(mi.UInt32(v), n-2) for v in (x, y)]
        s, t = x-mi.Float(ix), y-mi.Float(iy)
        index = ix*n+iy
        read = lambda off: dr.gather(mi.Float, self.values, index+off)
        return (1-s)*((1-t)*read(0)+t*read(1))+s*((1-t)*read(n)+t*read(n+1))


class DiffuseKernel:
    """Cosine basis with a coefficient generated from the RGB descriptor."""

    def __init__(self, rgb, generator):
        self.rgb = mi.Color3f(rgb)
        self.affine = generator.astype(float)

    def eval_pdf(self, wi, wo, active):
        valid = active & (wi.z > 1e-7) & (wo.z > 1e-7)
        p = dr.select(valid, wo.z/math.pi, 0)
        a = mi.Color3f(*(self.affine[0, c]+sum(self.rgb[j]*self.affine[j+1, c] for j in range(3)) for c in range(3)))
        return dr.maximum(a, 0)*p, p

    def sample(self, wi, u1, u2, active):
        wo = mi.warp.square_to_cosine_hemisphere(u2)
        f, p = self.eval_pdf(wi, wo, active)
        valid = p > 0
        return wo, p, f/dr.select(valid, p, 1.), valid


class ConductorKernel:
    """Continuous GGX basis, learned joint mask and physical visible-normal proposal."""

    def __init__(self, alpha, reflectance, visibility):
        self.alpha = alpha
        self.reflectance = mi.Color3f(reflectance)
        self.distribution = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, alpha, alpha, True)
        self.visibility = visibility

    def eval_pdf(self, wi, wo, active):
        valid = active & (wi.z > 1e-7) & (wo.z > 1e-7)
        wi, wo = plane_normal(valid, wi), plane_normal(valid, wo)
        h = dr.normalize(wi+wo)
        density = self.distribution.eval(h)
        g = self.visibility(*[
            v.z/dr.sqrt(dr.sqr(v.z)+self.alpha**2*(dr.sqr(v.x)+dr.sqr(v.y))) for v in (wi, wo)
        ])
        f = self.reflectance*(density*g/(4*wi.z))
        pdf = self.distribution.pdf(wi, h)/(4*dr.maximum(dr.dot(wo,h), 1e-9))
        return dr.select(valid, f, 0), dr.select(valid, pdf, 0)

    def sample(self, wi, u1, u2, active):
        h, _ = self.distribution.sample(plane_normal(active, wi), u2)
        wo = mi.reflect(wi, h)
        f, p = self.eval_pdf(wi, wo, active)
        valid = p > 0
        return wo, p, f/dr.select(valid, p, 1.), valid


class BoundSurfaces:
    """A material address selects its intrinsic action within one transport graph."""

    def __init__(self, bindings):
        self.bindings = bindings

    def eval_pdf(self, wi, wo, active):
        f, p = mi.Color3f(0), mi.Float(0)
        for mask, kernel in self.bindings:
            a, b = kernel.eval_pdf(wi, wo, active & mask)
            f, p = f+a, p+b
        return f, p

    def sample(self, wi, u1, u2, active):
        w, p, f, valid = mi.Vector3f(0,0,1), mi.Float(0), mi.Color3f(0), mi.Bool(False)
        for mask, kernel in self.bindings:
            wo, pdf, weight, used = kernel.sample(wi, u1, u2, active & mask)
            w, p, f, valid = dr.select(used, wo, w), p+pdf, f+dr.select(used,weight,0), valid | used
        return w, p, f, valid
