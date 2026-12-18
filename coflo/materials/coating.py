"""Coating response kernels over the reciprocal half-angle chart."""

import math

import drjit as dr
import mitsuba as mi
import numpy as np

from .surface import ggx


def zonal_coordinates(wi, wo):
    """Reciprocal half-angle chart for isotropic exterior reflection.

    The third coordinate spans only the relative azimuths for which both
    directions lie above the surface. The half-angle warp retains resolution
    around a narrow specular peak.
    """
    h = dr.normalize(wi + wo)
    cos_h = dr.clamp(h.z, 0.0, 1.0)
    cos_d = dr.clamp(dr.dot(wi, h), 0.0, 1.0)
    sin_h = dr.sqrt(dr.maximum(dr.squared_norm(mi.Vector2f(h.x, h.y)), 0.0))
    sin_d = dr.sqrt(dr.maximum(1.0 - cos_d * cos_d, 0.0))
    span = dr.minimum(sin_h * sin_d, cos_h * cos_d)
    phi = dr.abs(wi.z - wo.z) * 0.5 / dr.maximum(span, 1e-9)
    return (dr.sqrt(dr.acos(cos_h) * (2.0 / math.pi)),
            dr.acos(cos_d) * (2.0 / math.pi), dr.clamp(phi, 0.0, 1.0))


def direction_pairs(u):
    """Inverse chart used only to acquire local training targets."""
    h = np.clip(u[:, 0]**2 * np.pi/2, 1e-5, np.pi/2-1e-3)
    d = np.clip(u[:, 1] * np.pi/2, 1e-5, np.pi/2-1e-3)
    sh, ch, sd, cd = np.sin(h), np.cos(h), np.sin(d), np.cos(d)
    az = np.minimum(1.0, ch*cd / (sh*sd)) * np.minimum(u[:, 2], .9995)
    v = np.stack((az*ch, np.sqrt(1-az*az), -az*sh), axis=1) * sd[:, None]
    half = np.stack((sh, np.zeros_like(sh), ch), axis=1) * cd[:, None]
    return half+v, half-v


class CoatingResponse:
    """Positive reciprocal response over continuous directions.

    The coating's outer Fresnel reflection is a structural term. The fitted
    coefficients provide the residual action of the slab and conductor.
    GGX visible normals and cosine directions only propose new directions.
    """

    def __init__(self, coefficients, alpha_top, eta, alpha_base):
        self.extent = coefficients.shape[:3]
        self.values = mi.Float(np.ascontiguousarray(coefficients, dtype=np.float32).ravel())
        self.top = ggx(float(alpha_top))
        self.base = ggx(float(min(1.0, eta*alpha_base)))
        self.eta = float(eta)

    def residual(self, wi, wo):
        return lookup_rgb(self.values, self.extent, zonal_coordinates(wi, wo))

    def outer(self, wi, wo):
        h = dr.normalize(wi + wo)
        fresnel = mi.fresnel(dr.dot(wi, h), self.eta)[0]
        return fresnel*self.top.eval(h)*self.top.G(wi, wo, h)/(4.0*wi.z)

    def eval(self, wi, wo, active=True):
        valid = mi.Bool(active) & (wi.z > 1e-7) & (wo.z > 1e-7)
        normal = mi.Vector3f(0, 0, 1)
        wi, wo = dr.select(valid, wi, normal), dr.select(valid, wo, normal)
        return dr.select(valid, mi.Color3f(self.outer(wi, wo)) + self.residual(wi, wo)*wo.z, 0.0)

    def pdf(self, wi, wo, active=True):
        valid = mi.Bool(active) & (wi.z > 1e-7) & (wo.z > 1e-7)
        normal = mi.Vector3f(0, 0, 1)
        wi, wo = dr.select(valid, wi, normal), dr.select(valid, wo, normal)
        h = dr.normalize(wi + wo)
        spec = (self.top.pdf(wi, h) + self.base.pdf(wi, h))/(4.0*dr.maximum(dr.dot(wo, h), 1e-9))
        return dr.select(valid, .4*wo.z/math.pi + .3*spec, 0.0)

    def sample(self, wi, u1, u2, active=True):
        wi = dr.select(mi.Bool(active) & (wi.z > 1e-7), wi, mi.Vector3f(0, 0, 1))
        ht, _ = self.top.sample(wi, u2)
        hb, _ = self.base.sample(wi, u2)
        spec = mi.reflect(wi, dr.select(u1 < .7, ht, hb))
        wo = dr.select(u1 < .4, mi.warp.square_to_cosine_hemisphere(u2), spec)
        pdf = self.pdf(wi, wo, active)
        valid = mi.Bool(active) & (pdf > 0)
        f = self.eval(wi, wo, valid)
        return wo, pdf, dr.select(valid, f/dr.select(valid, pdf, 1.0), 0.0), valid


class CoatingBSDF(mi.BSDF):
    """Bind a fitted response to the stock CoFLO Mitsuba walker."""

    def __init__(self, props, response):
        super().__init__(props)
        self.response = response
        self.m_flags = mi.BSDFFlags.GlossyReflection | mi.BSDFFlags.DiffuseReflection | mi.BSDFFlags.FrontSide
        self.m_components = [self.m_flags]

    def eval(self, ctx, si, wo, active=True):
        return self.response.eval(si.wi, wo, active)

    def pdf(self, ctx, si, wo, active=True):
        return self.response.pdf(si.wi, wo, active)

    def eval_pdf(self, ctx, si, wo, active=True):
        return self.eval(ctx, si, wo, active), self.pdf(ctx, si, wo, active)

    def sample(self, ctx, si, u1, u2, active=True):
        wo, pdf, weight, _ = self.response.sample(si.wi, u1, u2, active & (si.wi.z > 1e-7))
        bs = dr.zeros(mi.BSDFSample3f)
        bs.wo, bs.pdf, bs.eta = wo, pdf, 1.0
        bs.sampled_type = mi.UInt32(+mi.BSDFFlags.GlossyReflection)
        bs.sampled_component = mi.UInt32(0)
        return bs, weight

    def to_string(self):
        return 'CoFLO coating response'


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
