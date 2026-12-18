"""Intrinsic material responses for the CoFLO point-source continuation."""

import math

import drjit as dr
import mitsuba as mi
import numpy as np


def vector(a):
    return mi.Vector3f(*(mi.Float(np.ascontiguousarray(a[:, c], dtype=np.float32)) for c in range(3)))


def rgb(a):
    return np.stack([np.asarray(a[c]) for c in range(3)], axis=-1)


def ggx(alpha):
    return mi.MicrofacetDistribution(mi.MicrofacetType.GGX, alpha, alpha, True)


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
        cell = [dr.clamp(u, 0.0, 1.0)*(n-1) for u, n in zip(zonal_coordinates(wi, wo), self.extent)]
        base = [dr.minimum(mi.UInt32(c), n-2) for c, n in zip(cell, self.extent)]
        fraction = [c-mi.Float(b) for c, b in zip(cell, base)]
        result = mi.Color3f(0)
        ny, nz = self.extent[1:]
        for bx in range(2):
            for by in range(2):
                for bz in range(2):
                    index = ((base[0]+bx)*ny*nz + (base[1]+by)*nz + base[2]+bz)*3
                    w = ((fraction[0] if bx else 1-fraction[0])
                         * (fraction[1] if by else 1-fraction[1])
                         * (fraction[2] if bz else 1-fraction[2]))
                    value = mi.Color3f(*(dr.gather(mi.Float, self.values, index+c) for c in range(3)))
                    result += value*w
        return result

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


class MirrorResponse:
    """Fitted isotropic conductor response with a visible-normal proposal."""

    def __init__(self, alpha, reflectance):
        self.alpha = float(alpha)
        self.reflectance = mi.Color3f(*map(float, reflectance))
        self.distribution = ggx(self.alpha)

    def eval(self, wi, wo, active=True):
        valid = mi.Bool(active) & (wi.z > 1e-7) & (wo.z > 1e-7)
        normal = mi.Vector3f(0, 0, 1)
        i, o = dr.select(valid, wi, normal), dr.select(valid, wo, normal)
        h = dr.normalize(i+o)
        si = dr.sqrt(dr.sqr(i.z) + self.alpha**2 * dr.maximum(1.0-dr.sqr(i.z), 0.0))
        so = dr.sqrt(dr.sqr(o.z) + self.alpha**2 * dr.maximum(1.0-dr.sqr(o.z), 0.0))
        f_cos = o.z*self.distribution.eval(h)/(2.0*(o.z*si + i.z*so))
        return dr.select(valid, self.reflectance*f_cos, 0.0)

    def sample(self, wi, u2, active=True):
        valid = mi.Bool(active) & (wi.z > 1e-7)
        wi = dr.select(valid, wi, mi.Vector3f(0, 0, 1))
        h, dens = self.distribution.sample(wi, u2)
        wo = mi.reflect(wi, h)
        pdf = dens/(4.0*dr.maximum(dr.dot(wo, h), 1e-9))
        valid &= (wo.z > 1e-7) & (pdf > 0.0)
        weight = self.eval(wi, wo, valid)/dr.select(valid, pdf, 1.0)
        return wo, dr.select(valid, pdf, 0.0), weight, valid
