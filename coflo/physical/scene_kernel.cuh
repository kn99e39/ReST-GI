// A scene for kernels that trace rays (coflo.physical.scene_kernel): its triangles at their present poses, its materials, textures and emitters,
// and what a path tracer asks of them, with the conventions and the arithmetic of Mitsuba 3.5, which stays the reference for every number here.
// Nothing in this file needs Mitsuba or Dr.Jit when a kernel runs. Everything but ``Scene`` lives in the namespace ``tracer``.
//
//     const Hit hit = nearest(scene.world, o, d, 0, tracer::FAR);              // kernel.cuh; hit.prim < 0: the ray leaves the scene
//     const tracer::Surface x = tracer::surface(scene, hit);                   // the point, its normals and shading frame, uv, shape, material
//     const vec wi = tracer::to_local(x, -1 * d);                              // directions of a material: in the shading frame, away from the surface
//     tracer::eval(scene, x.material, x.u, x.v, wi, wo, value);                // f(wi, wo) cos(wo), RGB: Mitsuba's bsdf.eval
//
// Directions. ``wi`` and ``wo`` of a material point away from the surface, in its shading frame (z: the shading normal). A value of ``eval`` holds
// the cosine at wo. Densities of directions are per solid angle. Radiance is RGB, in the units of the scene. Lengths are those of the scene.
// A material with two sides (Mitsuba's twosided) answers on the side of wi as on its front; any other answers 0 from behind, in the shading frame:
// as in Mitsuba, the geometric normal takes no part in it.
#pragma once
#include "kernel.cuh"

struct Scene {
    long long world;                            // what a ray asks: every shape at its present pose (nearest, passes)
    const int *face, *owner;                    // [triangles, 3]: the vertices of a triangle; [triangles]: its shape. A hit names a triangle of these
    const float *position, *normal, *uv;        // of the vertices, as the shapes were loaded: [vertices, 3], [vertices, 3] (of shapes with normals), [vertices, 2]
    const int *shape;                           // [shapes, S_COLUMNS]
    const float *pose;                          // [shapes, 3, 4]: the rigid motion from where a shape was loaded to where it stands
    const int *material;                        // [materials, M_COLUMNS]
    const float *matter;                        // [materials, F_COLUMNS]
    const int *texture;                         // [textures, T_COLUMNS]
    const float *mapping, *texel;               // [textures, 2, 3]: from uv to the texture's own; the texels of all textures, RGB
    const int *light;                           // [lights, L_COLUMNS]
    const float *glow;                          // [lights, G_COLUMNS]
    const float *lamp;                          // [lights, 8]: what a choice among them asks (pull), at the present poses: of an area light the middle, luminance times area, the mean normal, the mean square of the way from the middle;
                                                // of the environment luminance times pi, and -1 at the end
    const float *chance;                        // of the triangles of the area lights, light after light: the share of its area up to and with each
    const float *sky, *sky_turn;                // the environment map [sky_height, sky_width, 3] (its last column is its first); [2, 3, 3]: from its frame to the world, and back
    const float *sky_node, *sky_row, *sky_cell; // the density that directions are drawn with, at the map's nodes; the share of the rows of cells up to each; in a row, of its cells
    int lights, sky_light, sky_width, sky_height;       // sky_light: the light that is the environment, -1 if there is none
    float sky_scale;
};

namespace tracer {

// the columns of the tables (scene_kernel.py holds the same lists)
enum { S_FIRST, S_FLAGS, S_MATERIAL, S_LIGHT, S_SURFACE, S_COLUMNS };       // of a shape: its first triangle, flags, material, the light it is or -1, the carrier's surface it is or -1
enum { SMOOTH = 1, MAPPED = 2, TWO_SIDED = 4, FLIPPED = 8, QUAD = 16 };     // .. flags: has vertex normals, has texture coordinates, is a carrier surface with two sides, normals turned over
                                                                            //    (flip_normals), is Mitsuba's rectangle (two triangles here; its hits name the triangle 0, as Mitsuba's do)
enum { M_KIND, M_FLAGS, M_DIFFUSE, M_SPECULAR, M_COLUMNS };                 // of a material: kind, flags, the textures of its two reflectances or -1
enum { DIFFUSE, PLASTIC, CONDUCTOR, GLASS, BODY };                          // .. kinds: the boundary of a medium of the index of what is around it (BODY; F_DIFFUSE: its scattering albedo, F_N: its extinction, F_ALPHA: how far
                                                                            //    from the boundary a ray inside starts), Mitsuba's diffuse, roughplastic, roughconductor, roughdielectric (F_DIFFUSE: its specular transmittance)
enum { BOTH_SIDES = 1, GGX = 2, NONLINEAR = 4 };                            // .. flags: twosided; ggx in place of beckmann; roughplastic's nonlinear
enum { F_DIFFUSE = 0, F_SPECULAR = 3, F_ALPHA = 6, F_ETA, F_INV_ETA_2, F_INSIDE, F_WEIGHT, F_N, F_K = 14, F_THROUGH = 17, THROUGH = 64, F_COLUMNS = F_THROUGH + THROUGH };
enum { T_FIRST, T_WIDTH, T_HEIGHT, T_COLUMNS };                             // of a texture: its first texel, its size
enum { L_KIND, L_SHAPE, L_FIRST, L_TRIANGLES, L_MAP, L_COLUMNS };           // of a light: kind, its shape, its first triangle in ``chance`` and their number, the texture of its radiance or -1
enum { SKY_MAP, SKY_FLAT, AREA };                                           // .. kinds: Mitsuba's envmap, constant, area
enum { G_CHANCE = 0, G_RADIANCE = 1, G_AREA = 4, G_MEAN, G_MIDDLE, G_FACING = G_MIDDLE + 3, G_SIZE = G_FACING + 3, G_COLUMNS };     // .. Mitsuba's probability that a direction is drawn towards it, radiance, area; for the choice among
                                                                            // several (Choice): the luminance of its radiance in the mean, and of an area light, as loaded: the middle of its area, the mean of its normals, the mean square of the distances from the middle

enum { STANDING = 1, MOVING = 254, ALL = 255 };       // kinds of shapes, for a ray that asks some alone (passes): that never moved, that moved (KernelScene.loose: a bit for each of the large bodies, KernelScene.kinds); all
constexpr real FAR = real(1e30);                    // further than any scene
constexpr real INV_PI = real(0.31830988618379067154);
constexpr real RAY = real(1500 * 5.9604644775390625e-8), SHADOW = 10 * RAY;    // Mitsuba's RayEpsilon and ShadowEpsilon

FN real sqr(real x) { return x * x; }
FN real root(real x) { return sqrt(most(x, 0_r)); }
FN vec read3(const float *x) { return {real(x[0]), real(x[1]), real(x[2])}; }
FN vec unit(vec a) { return (1 / norm(a)) * a; }
FN vec blend(vec a, real s, vec b) { return {fma(a.x, s, b.x), fma(a.y, s, b.y), fma(a.z, s, b.z)}; }       // a s + b
FN vec across(vec a, vec b) { return {fma(a.y, b.z, -(a.z * b.y)), fma(a.z, b.x, -(a.x * b.z)), fma(a.x, b.y, -(a.y * b.x))}; }     // a x b, each difference rounded as Dr.Jit rounds it
FN vec turned(const float *m, vec v) { return {m[0] * v.x + m[1] * v.y + m[2] * v.z, m[4] * v.x + m[5] * v.y + m[6] * v.z, m[8] * v.x + m[9] * v.y + m[10] * v.z}; }
FN vec carried(const float *m, vec p) { return turned(m, p) + vec{real(m[3]), real(m[7]), real(m[11])}; }
FN vec rotated(const float *m, vec v) { return {m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z, m[6] * v.x + m[7] * v.y + m[8] * v.z}; }      // by a [3, 3]

// ---------------------------------------------------------------------------------------------------- random numbers
// A number in [0, 1) for every (lane, dimension, seed): the same whenever it is asked for, and for one lane and seed never the same 32 bits in two
// dimensions (each step is a one-to-one map of them). lane: a ray, a pixel, a sample; dimension: which decision of its path the number is for.
FN unsigned mixed(unsigned x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }          // (lowbias32, Wellons 2018)
FN float uniform(unsigned lane, unsigned dimension, unsigned seed) {
    return (mixed(mixed(lane ^ 0x9e3779b9u * (seed + 1)) + 0x85ebca6bu * (dimension + 1)) >> 8) * 0x1p-24f;
}

// ---------------------------------------------------------------------------------------------------- the surface at a hit
struct Surface {
    vec p, ng;                      // the point; the normal of its triangle (Mitsuba's si.n)
    vec n, s, t;                    // the shading frame (si.sh_frame): its normal, from the vertex normals where the shape has them, and its tangents
    real u, v;                      // texture coordinates (si.uv); of a shape without them the weights of the triangle's second and third corner
    int shape, prim;                // the shape, and the triangle as the shape counts it (si.prim_index; 0 on a rectangle)
    int material, light, surface;   // light: the emitter that the shape is, or -1; surface: the carrier's surface that it is, or -1
    int flags;                      // of the shape (SMOOTH, MAPPED, TWO_SIDED, FLIPPED, QUAD)
};

// Mitsuba's coordinate_system: a tangent of n (Duff et al. 2017)
FN vec tangent(vec n) {
    const real sign = copysign(1_r, n.z), a = -1 / (sign + n.z), b = n.x * n.y * a;
    return {sign * (sqr(n.x) * a) + 1, sign * b, -sign * n.x};
}

// what a hit of ``nearest`` on scene.world is: Mitsuba's compute_surface_interaction for a triangle. (hit.prim counts through all shapes.)
FN Surface surface(const Scene &scene, const Hit &hit) {
    Surface x;
    x.shape = scene.owner[hit.prim];
    const int *row = scene.shape + size_t(x.shape) * S_COLUMNS, *corner = scene.face + size_t(hit.prim) * 3;
    const float *m = scene.pose + size_t(x.shape) * 12;
    x.flags = row[S_FLAGS], x.material = row[S_MATERIAL], x.light = row[S_LIGHT], x.surface = row[S_SURFACE];
    x.prim = x.flags & QUAD ? 0 : hit.prim - row[S_FIRST];
    const real b1 = hit.u, b2 = hit.v, b0 = 1 - b1 - b2;
    const vec p0 = read3(scene.position + size_t(corner[0]) * 3), p1 = read3(scene.position + size_t(corner[1]) * 3), p2 = read3(scene.position + size_t(corner[2]) * 3);
    const vec e1 = p1 - p0, e2 = p2 - p0, flat = unit(across(e1, e2));
    vec up = flat;
    x.p = carried(m, blend(p0, b0, blend(p1, b1, b2 * p2)));
    x.ng = turned(m, flat);
    vec along = tangent(x.ng);              // (of the normal in the world: Mitsuba has the triangles of a moved shape there)
    x.u = b1, x.v = b2;
    if (x.flags & MAPPED) {
        const float *t0 = scene.uv + size_t(corner[0]) * 2, *t1 = scene.uv + size_t(corner[1]) * 2, *t2 = scene.uv + size_t(corner[2]) * 2;
        x.u = fma(real(t2[0]), b2, fma(real(t1[0]), b1, t0[0] * b0)), x.v = fma(real(t2[1]), b2, fma(real(t1[1]), b1, t0[1] * b0));
        const real ax = real(t1[0]) - t0[0], ay = real(t1[1]) - t0[1], bx = real(t2[0]) - t0[0], by = real(t2[1]) - t0[1], det = fma(ax, by, -(ay * bx));
        if (det != 0) along = turned(m, (1 / det) * (by * e1 - ay * e2));
    }
    if (x.flags & SMOOTH)
        up = unit(blend(read3(scene.normal + size_t(corner[2]) * 3), b2, blend(read3(scene.normal + size_t(corner[1]) * 3), b1, b0 * read3(scene.normal + size_t(corner[0]) * 3))));
    x.n = turned(m, up);
    x.s = unit(along - dot(x.n, along) * x.n);
    if (x.flags & FLIPPED) x.ng = -1 * x.ng, x.n = -1 * x.n;
    x.t = cross(x.n, x.s);
    return x;
}

FN vec to_local(const Surface &x, vec w) { return {dot(w, x.s), dot(w, x.t), dot(w, x.n)}; }
FN vec to_world(const Surface &x, vec w) { return w.x * x.s + w.y * x.t + w.z * x.n; }

// tracing.facing, for a ray that arrived along d: a carrier surface with two sides that was hit from behind gets its shading frame turned, so that
// what follows sees a hit on a front; and the geometric normal goes to the side that the ray came from. Returns whether the frame was turned.
FN bool face(Surface &x, vec d) {
    const bool turn = (x.flags & TWO_SIDED) && dot(d, x.n) > 0;
    if (turn) x.t = -1 * x.t, x.n = -1 * x.n;
    if (dot(d, x.n) < 0 && dot(d, x.ng) > 0) x.ng = -1 * x.ng;
    return turn;
}

// where a ray along d starts that leaves the surface (Mitsuba's offset_p), and whether nothing lies between the surface and the point at
// ``distance`` along the unit direction d (its spawn_ray_to with ray_test); distance = FAR: nothing at all on the way out
FN vec leave(const Surface &x, vec d) {
    const real size = (1 + most(most(fabs(x.p.x), fabs(x.p.y)), fabs(x.p.z))) * RAY;
    return blend(x.ng, dot(x.ng, d) < 0 ? -size : size, x.p);
}
// kinds: of the shapes of these kinds
FN bool reaches(const Scene &scene, const Surface &x, vec d, real distance, unsigned kinds = ALL) {
    const vec o = leave(x, d);
    if (distance >= FAR) return passes(scene.world, o, d, 0, FAR, kinds);
    const vec way = x.p + distance * d - o;
    const real length = norm(way);
    return passes(scene.world, o, (1 / length) * way, 0, length * (1 - SHADOW), kinds);
}

// ---------------------------------------------------------------------------------------------------- textures
// A texture at (u, v), as Mitsuba's bitmap texture answers on a GPU (bilinear, repeated): the texture unit of the device keeps 21 bits of the
// wrapped coordinate, rounds the place to 1 / 256 of a texel, and gives the four texels weights of 1 / 256 (found on this hardware; the gate of scene_kernel.py
// measures every texture against its plugin, tests/test_coflo_scene_kernel.py has it to 1e-6). The texel k of an axis of n texels has its centre at (k + 1/2) / n; row 0 is the top row of the image.
FN void texture(const Scene &scene, int k, real u, real v, float *rgb) {
    const int *row = scene.texture + size_t(k) * T_COLUMNS;
    const float *m = scene.mapping + size_t(k) * 6;
    const float at[2] = {fmaf(m[1], float(v), fmaf(m[0], float(u), m[2])), fmaf(m[4], float(v), fmaf(m[3], float(u), m[5]))};      // (Mitsuba's to_uv, in its arithmetic)
    int first[2], weight[2];
    for (int axis = 0; axis < 2; ++axis) {
        const long long place = ((long long)floor(double(at[axis]) * 2097152.) & 2097151) * row[T_WIDTH + axis];
        const long long texel = ((place + 4096) >> 13) - 128;
        first[axis] = int(texel >> 8), weight[axis] = int(texel & 255);
    }
    const int w11 = (weight[0] * weight[1] + 128) >> 8, w10 = weight[0] - w11, w01 = weight[1] - w11, w00 = 256 - weight[0] - weight[1] + w11;
    const int W = row[T_WIDTH], H = row[T_HEIGHT], i0 = ((first[0] % W) + W) % W, i1 = (i0 + 1) % W, j0 = ((first[1] % H) + H) % H, j1 = (j0 + 1) % H;
    const float *texels = scene.texel + size_t(row[T_FIRST]) * 3, *a = texels + (size_t(j0) * W + i0) * 3, *b = texels + (size_t(j0) * W + i1) * 3,
                *c = texels + (size_t(j1) * W + i0) * 3, *d = texels + (size_t(j1) * W + i1) * 3;
    for (int channel = 0; channel < 3; ++channel) rgb[channel] = (w00 * a[channel] + w10 * b[channel] + w01 * c[channel] + w11 * d[channel]) * (1 / 256.f);
}

// a colour that is one value everywhere, or a texture
FN void colour(const Scene &scene, const float *value, int map, real u, real v, float *rgb) {
    if (map >= 0) texture(scene, map, u, v, rgb);
    else rgb[0] = value[0], rgb[1] = value[1], rgb[2] = value[2];
}

// ---------------------------------------------------------------------------------------------------- materials
// The functions of Mitsuba's microfacet.h and fresnel.h, in its arithmetic. m: a microfacet normal; alpha: the roughness (isotropic).
FN real facets(bool ggx, real alpha, vec m) {                           // MicrofacetDistribution::eval
    const real cos_2 = sqr(m.z);
    const real result = ggx ? 1 / (PI * sqr(alpha) * sqr(sqr(m.x / alpha) + sqr(m.y / alpha) + cos_2)) : exp(-(sqr(m.x / alpha) + sqr(m.y / alpha)) / cos_2) / (PI * sqr(alpha) * sqr(cos_2));
    return result * m.z > real(1e-20) ? result : 0;
}

FN real smith(bool ggx, real alpha, vec v, vec m) {                     // MicrofacetDistribution::smith_g1
    const real xy_alpha_2 = sqr(alpha * v.x) + sqr(alpha * v.y), tan_theta_alpha_2 = xy_alpha_2 / sqr(v.z);
    if (dot(v, m) * v.z <= 0) return 0;
    if (xy_alpha_2 == 0) return 1;
    if (ggx) return 2 / (1 + sqrt(1 + tan_theta_alpha_2));
    const real a = 1 / sqrt(tan_theta_alpha_2), a_sqr = sqr(a);
    return a >= real(1.6) ? 1 : (real(3.535) * a + real(2.181) * a_sqr) / (1 + real(2.276) * a + real(2.577) * a_sqr);
}

FN real fresnel(real cos_theta_i, real eta) {                           // of a dielectric, unpolarized: the reflected share
    const real eta_it = cos_theta_i >= 0 ? eta : 1 / eta, eta_ti = cos_theta_i >= 0 ? 1 / eta : eta;
    const real cos_theta_t_sqr = fma(-fma(-cos_theta_i, cos_theta_i, 1_r), eta_ti * eta_ti, 1_r);
    const real cos_i = fabs(cos_theta_i), cos_t = root(cos_theta_t_sqr);
    if (eta == 1) return 0;
    if (cos_i == 0) return 1;
    const real a_s = fma(-eta_it, cos_t, cos_i) / fma(eta_it, cos_t, cos_i), a_p = fma(-eta_it, cos_i, cos_t) / fma(eta_it, cos_i, cos_t);
    return real(.5) * (sqr(a_s) + sqr(a_p));
}

FN real fresnel_conductor(real cos_theta_i, real eta_r, real eta_i) {
    const real cos_theta_i_2 = cos_theta_i * cos_theta_i, sin_theta_i_2 = 1 - cos_theta_i_2, sin_theta_i_4 = sin_theta_i_2 * sin_theta_i_2;
    const real temp_1 = eta_r * eta_r - eta_i * eta_i - sin_theta_i_2, a_2_pb_2 = root(temp_1 * temp_1 + 4 * eta_i * eta_i * eta_r * eta_r), a = root(real(.5) * (a_2_pb_2 + temp_1));
    const real term_1 = a_2_pb_2 + cos_theta_i_2, term_2 = 2 * cos_theta_i * a, r_s = (term_1 - term_2) / (term_1 + term_2);
    const real term_3 = a_2_pb_2 * cos_theta_i_2 + sin_theta_i_4, term_4 = term_2 * sin_theta_i_2, r_p = r_s * (term_3 - term_4) / (term_3 + term_4);
    return real(.5) * (r_s + r_p);
}

// roughplastic: the share of the light from the cosine mu that goes through the rough boundary (its table over the cosine, lerp_gather)
FN real through(const float *matter, real mu) {
    const real x = mu * (THROUGH - 1);
    const int k = least(int(x), THROUGH - 2);
    return fma(real(matter[F_THROUGH + k + 1]) - matter[F_THROUGH + k], x - k, real(matter[F_THROUGH + k]));
}

// roughplastic: the probability that ``sample`` draws from the glossy part, for light from the cosine mu
FN real glossy_share(const float *matter, real mu) {
    const real t = through(matter, mu), glossy = (1 - t) * matter[F_WEIGHT], matte = t * (1 - matter[F_WEIGHT]);
    return glossy / (glossy + matte);
}

FN bool body(const Scene &scene, int material) { return scene.material[size_t(material) * M_COLUMNS + M_KIND] == BODY; }             // a medium begins here: no response of its own (eval_pdf: 0), the states hold what it sends
FN bool clear(const Scene &scene, int material) { return scene.material[size_t(material) * M_COLUMNS + M_KIND] == GLASS; }           // light goes through: directions on both sides
// What the inside of a glass object (F_N: its absorption) leaves of light that came to its surface from inside, along ``length``: wi, in the frame of the surface, points back along the way
FN void dimmed(const Scene &scene, int material, vec wi, real length, float *flux) {
    if (!clear(scene, material) || wi.z >= 0) return;
    const float *takes = scene.matter + size_t(material) * F_COLUMNS + F_N;
    if (takes[0] + takes[1] + takes[2] > 0) for (int c = 0; c < 3; ++c) flux[c] *= float(exp(-takes[c] * length));
}
FN bool glossy(const Scene &scene, int material) { return scene.material[size_t(material) * M_COLUMNS + M_KIND] != DIFFUSE && !body(scene, material); }       // has a part that is not diffuse
FN bool two_sided(const Scene &scene, int material) { return scene.material[size_t(material) * M_COLUMNS + M_FLAGS] & BOTH_SIDES; }
FN real roughness(const Scene &scene, int material) { return scene.matter[size_t(material) * F_COLUMNS + F_ALPHA]; }                 // of the glossy part

// roughdielectric: f(wi, wo) |cos(wo)| for radiance (what goes through is divided by the square of the index, as Mitsuba has it for paths from the camera), without the two colours; the density of wo
FN real glass(bool ggx, real alpha, real index, vec wi, vec wo, real &value) {
    value = 0;
    if (wi.z == 0 || wo.z == 0) return 0;
    const bool reflected = wi.z * wo.z > 0;
    const real eta = wi.z > 0 ? index : 1 / index;
    vec m = unit(wi + (reflected ? 1_r : eta) * wo);
    if (m.z < 0) m = -1 * m;
    const real a = dot(wi, m), b = dot(wo, m), D = facets(ggx, alpha, m), seen = smith(ggx, alpha, wi, m), F = fresnel(a, index);
    if (!(a * wi.z > 0) || !(b * wo.z > 0)) return 0;
    const real G = seen * smith(ggx, alpha, wo, m), visible = D * seen * fabs(a) / fabs(wi.z);
    if (reflected) {
        value = F * D * G / (4 * fabs(wi.z));
        return visible * F / (4 * fabs(b));
    }
    const real square = sqr(a + eta * b);
    value = fabs((1 - F) * D * G * a * b / (wi.z * square));
    return visible * (1 - F) * eta * eta * fabs(b) / square;
}

// f(wi, wo) cos(wo) of a material at the texture coordinates (u, v), all its components together (Mitsuba's bsdf.eval), into value [3]. Returns the
// density per solid angle that ``sample`` draws wo with, given wi.
FN real eval_pdf(const Scene &scene, int material, real u, real v, vec wi, vec wo, float *value) {
    value[0] = value[1] = value[2] = 0;
    const int *row = scene.material + size_t(material) * M_COLUMNS;
    const float *matter = scene.matter + size_t(material) * F_COLUMNS;
    if (row[M_KIND] == BODY) return 0;
    if (row[M_KIND] == GLASS) {
        real f;
        const real density = glass(row[M_FLAGS] & GGX, matter[F_ALPHA], matter[F_ETA], wi, wo, f);
        const bool reflected = wi.z * wo.z > 0;
        if (f > 0) colour(scene, matter + (reflected ? F_SPECULAR : F_DIFFUSE), row[reflected ? M_SPECULAR : M_DIFFUSE], u, v, value);
        for (int c = 0; c < 3; ++c) value[c] = float(value[c] * f);
        return density;
    }
    if (wi.z < 0) {
        if (!(row[M_FLAGS] & BOTH_SIDES)) return 0;
        wi.z = -wi.z, wo.z = -wo.z;
    }
    if (!(wi.z > 0 && wo.z > 0)) return 0;
    const real matte = INV_PI * wo.z;
    float rgb[3];
    if (row[M_KIND] == DIFFUSE) {
        colour(scene, matter + F_DIFFUSE, row[M_DIFFUSE], u, v, rgb);
        for (int c = 0; c < 3; ++c) value[c] = float(rgb[c] * INV_PI * wo.z);
        return matte;
    }
    const bool ggx = row[M_FLAGS] & GGX;
    const real alpha = matter[F_ALPHA];
    const vec h = unit(wo + wi);
    const real D = facets(ggx, alpha, h), seen = smith(ggx, alpha, wi, h), lobe = D * seen / (4 * wi.z), mirrored = D * (seen * smith(ggx, alpha, wo, h)) / (4 * wi.z);
    colour(scene, matter + F_SPECULAR, row[M_SPECULAR], u, v, rgb);
    if (row[M_KIND] == CONDUCTOR) {
        if (D != 0) for (int c = 0; c < 3; ++c) value[c] = float(fresnel_conductor(dot(wi, h), matter[F_N + c], matter[F_K + c]) * (mirrored * rgb[c]));
        return dot(wi, h) > 0 && dot(wo, h) > 0 ? lobe : 0;
    }
    const real F = fresnel(dot(wi, h), matter[F_ETA]), coat = F * D * (seen * smith(ggx, alpha, wo, h)) / (4 * wi.z);
    const real under = INV_PI * matter[F_INV_ETA_2] * wo.z * through(matter, wi.z) * through(matter, wo.z), share = glossy_share(matter, wi.z);
    float body[3];
    colour(scene, matter + F_DIFFUSE, row[M_DIFFUSE], u, v, body);
    for (int c = 0; c < 3; ++c) {
        const real inside = (row[M_FLAGS] & NONLINEAR) ? body[c] * matter[F_INSIDE] : real(matter[F_INSIDE]);
        value[c] = float(coat * rgb[c] + body[c] / (1 - inside) * under);
    }
    return lobe * share + (1 - share) * matte;
}

// The diffuse part of that alone: f(wi, wo) cos(wo) for a direction wo with the cosine mu, on the side of wi; it depends on nothing else of wo. 0 for a conductor and for glass
FN void matte(const Scene &scene, int material, real u, real v, vec wi, real mu, float *value) {
    const int *row = scene.material + size_t(material) * M_COLUMNS;
    const float *matter = scene.matter + size_t(material) * F_COLUMNS;
    value[0] = value[1] = value[2] = 0;
    if (wi.z < 0) {
        if (!(row[M_FLAGS] & BOTH_SIDES)) return;
        wi.z = -wi.z;
    }
    if (row[M_KIND] >= CONDUCTOR || !(wi.z > 0 && mu > 0)) return;
    float body[3];
    colour(scene, matter + F_DIFFUSE, row[M_DIFFUSE], u, v, body);
    const real under = row[M_KIND] == DIFFUSE ? INV_PI * mu : INV_PI * matter[F_INV_ETA_2] * mu * through(matter, wi.z) * through(matter, mu);
    for (int c = 0; c < 3; ++c) {
        const real inside = row[M_KIND] == DIFFUSE ? 0_r : (row[M_FLAGS] & NONLINEAR) ? body[c] * matter[F_INSIDE] : real(matter[F_INSIDE]);
        value[c] = float(body[c] / (1 - inside) * under);
    }
}

FN void eval(const Scene &scene, int material, real u, real v, vec wi, vec wo, float *value) { eval_pdf(scene, material, u, v, wi, wo, value); }
FN real pdf(const Scene &scene, int material, real u, real v, vec wi, vec wo) { float value[3]; return eval_pdf(scene, material, u, v, wi, wo, value); }

// Mitsuba's eval_diffuse_reflectance: the reflectance of the diffuse part where a material has one, else pi f(wi, n) (which depends on wi)
FN void diffuse_reflectance(const Scene &scene, int material, real u, real v, vec wi, float *rgb) {
    const int *row = scene.material + size_t(material) * M_COLUMNS;
    if (row[M_KIND] < CONDUCTOR || row[M_KIND] == BODY) return colour(scene, scene.matter + size_t(material) * F_COLUMNS + F_DIFFUSE, row[M_DIFFUSE], u, v, rgb);
    if (row[M_FLAGS] & BOTH_SIDES) wi.z = fabs(wi.z);
    eval_pdf(scene, material, u, v, wi, vec{0, 0, 1}, rgb);
    for (int c = 0; c < 3; ++c) rgb[c] *= float(PI);
}

// a point of the unit disk for one of the unit square, and a direction of the upper half space with a density of cos / pi (Mitsuba's warps)
FN void disk(real r1, real r2, real &x, real &y) {
    const real a = 2 * r1 - 1, b = 2 * r2 - 1;
    const bool steep = fabs(a) < fabs(b);
    const real r = steep ? b : a, other = steep ? a : b;
    real phi = real(.25) * PI * other / r;
    if (steep) phi = real(.5) * PI - phi;
    if (a == 0 && b == 0) phi = 0;
    x = r * cos(phi), y = r * sin(phi);
}
FN vec cosine_direction(real r1, real r2) {
    real x, y;
    disk(r1, r2, x, y);
    return {x, y, root(1 - x * x - y * y)};
}

// a microfacet normal among those that wi sees (wi.z > 0), with the density facets(m) smith(wi, m) dot(wi, m) / wi.z: MicrofacetDistribution::sample
// for visible normals. Beckmann: Mitsuba inverts the distribution by three steps of Newton; here by as many as it takes, since the lobes are narrow
// and the density above is taken as exact by those who weight with it.
FN vec visible_normal(bool ggx, real alpha, vec wi, real r1, real r2) {
    const vec stretched = unit(vec{alpha * wi.x, alpha * wi.y, wi.z});
    const real sin_2 = sqr(stretched.x) + sqr(stretched.y), over = 1 / sqrt(sin_2), cos_theta = stretched.z;
    const real cos_phi = sin_2 <= real(4 * 5.9604644775390625e-8) ? 1_r : between(stretched.x * over, -1_r, 1_r), sin_phi = sin_2 <= real(4 * 5.9604644775390625e-8) ? 0_r : between(stretched.y * over, -1_r, 1_r);
    real sx, sy;
    if (ggx) {
        real x, y;
        disk(r1, r2, x, y);
        const real s = real(.5) * (1 + cos_theta);
        y = fma(y - root(1 - sqr(x)), s, root(1 - sqr(x)));
        const real z = root(1 - x * x - y * y), sin_theta = root(1 - sqr(cos_theta)), scale = 1 / fma(sin_theta, y, cos_theta * z);
        sx = fma(cos_theta, y, -(sin_theta * z)) * scale, sy = x * scale;
    } else {
        const real tan_theta = root(fma(-cos_theta, cos_theta, 1_r)) / cos_theta, cot_theta = 1 / tan_theta, top = erf(cot_theta), over_root_pi = real(0.5641895835477563);
        const real low = real(-.999999), high = least(top, real(.999999));
        r1 = between(r1, real(1e-6), 1 - real(1e-6)), r2 = between(r2, real(1e-6), 1 - real(1e-6));
        real x = top - (top + 1) * erf(sqrt(-log(r1)));
        const real goal = r1 * (1 + top + over_root_pi * tan_theta * exp(-sqr(cot_theta)));
        for (int step = 0; step < 8; ++step) {
            x = between(x, low, high);
            const real slope = erfinv(x), value = 1 + x + over_root_pi * tan_theta * exp(-sqr(slope)) - goal, change = value / most(1 - slope * tan_theta, real(1e-6));
            x -= change;
            if (fabs(change) < real(1e-7)) break;
        }
        sx = erfinv(between(x, low, high)), sy = erfinv(2 * r2 - 1);
    }
    return unit(vec{-(cos_phi * sx - sin_phi * sy) * alpha, -(sin_phi * sx + cos_phi * sy) * alpha, 1});
}

struct Scattered {
    vec wo;                 // the direction that was drawn, in the shading frame
    real pdf;               // its density per solid angle; 0: nothing was drawn (a one-sided material from behind, a direction below the surface)
    float weight[3];        // f(wi, wo) cos(wo) / pdf
    bool glossy;            // drawn from the glossy part (of a roughplastic: its coat)
};

// A direction drawn from a material for light or sight from wi. pick, r1, r2: three numbers in [0, 1). The parts are chosen as Mitsuba's
// plugins choose them (roughplastic: by its specular sampling weight and the share that goes through the boundary); pdf is the density of all
// parts together, the one that eval_pdf returns. Of glass wo can lie on the other side; light: a path that carries flux from a source, which
// a boundary between two indices does not divide by the square of the index. only: 1, 2: of glass what comes back, what goes through, for a caller who follows both: the weight then holds the share of the light that
// goes there, and pdf stays the density of ``eval_pdf``, for weights against another way to find the same light.
FN Scattered sample(const Scene &scene, int material, real u, real v, vec wi, real pick, real r1, real r2, bool light = false, int only = 0) {
    Scattered out = {vec{0, 0, 1}, 0, {0, 0, 0}, false};
    const int *row = scene.material + size_t(material) * M_COLUMNS;
    const float *matter = scene.matter + size_t(material) * F_COLUMNS;
    if (row[M_KIND] == BODY) return out;
    if (row[M_KIND] == GLASS) {
        if (wi.z == 0) return out;
        const vec m = visible_normal(row[M_FLAGS] & GGX, matter[F_ALPHA], wi.z < 0 ? -1 * wi : wi, r1, r2);
        const real index = matter[F_ETA], c = dot(wi, m), over = c >= 0 ? 1 / index : index, square = 1 - (1 - c * c) * over * over;     // (over: the index here over that beyond)
        const real back = fresnel(c, index);
        const bool through = only ? only == 2 : pick >= back && square > 0;
        if (through && !(square > 0)) return out;
        out.wo = through ? unit((c * over + (c >= 0 ? -sqrt(most(square, 0_r)) : sqrt(most(square, 0_r)))) * m - over * wi) : 2 * c * m - wi;
        float value[3];
        out.glossy = true, out.pdf = eval_pdf(scene, material, u, v, wi, out.wo, value);
        if (!(out.pdf > 0) || (out.wo.z * wi.z > 0) == through) { out.pdf = 0; return out; }
        for (int k = 0; k < 3; ++k) out.weight[k] = float(value[k] / out.pdf * (light && through ? 1 / (over * over) : 1_r) * (only ? (through ? 1 - back : back) : 1_r));
        return out;
    }
    const bool behind = wi.z < 0;
    if (behind && !(row[M_FLAGS] & BOTH_SIDES)) return out;
    if (behind) wi.z = -wi.z;
    if (!(wi.z > 0)) return out;
    out.glossy = row[M_KIND] == CONDUCTOR || (row[M_KIND] == PLASTIC && pick < glossy_share(matter, wi.z));
    if (out.glossy) {
        const vec m = visible_normal(row[M_FLAGS] & GGX, matter[F_ALPHA], wi, r1, r2);
        out.wo = 2 * dot(wi, m) * m - wi;
    } else
        out.wo = cosine_direction(r1, r2);
    float value[3];
    out.pdf = eval_pdf(scene, material, u, v, wi, out.wo, value);
    if (!(out.pdf > 0) || !(out.wo.z > 0)) out.pdf = 0;
    else for (int c = 0; c < 3; ++c) out.weight[c] = float(value[c] / out.pdf);
    if (behind) out.wo.z = -out.wo.z;
    return out;
}

// ---------------------------------------------------------------------------------------------------- emitters
// The environment map at the place (a, b) of a direction (sky_place: a goes around, b from the pole down): Mitsuba's envmap, eval_spectrum. The
// nodes of the map lie half a column further around than the places of the directions say: a node (i, j) of the table is the direction at
// a = (i + 1/2) / (sky_width - 1), b = j / (sky_height - 1).
FN void sky_at(const Scene &scene, real a, real b, float *L) {
    const int W = scene.sky_width, H = scene.sky_height;
    a -= real(.5) / (W - 1);
    a = (a - floor(a)) * (W - 1), b = (b - floor(b)) * (H - 1);
    const int i = least(int(a), W - 2), j = least(int(b), H - 2);
    const real w1 = a - i, w0 = 1 - w1, h1 = b - j, h0 = 1 - h1;
    const float *v00 = scene.sky + (size_t(j) * W + i) * 3, *v01 = v00 + size_t(W) * 3;
    for (int c = 0; c < 3; ++c) L[c] = float(fma(h0, fma(w0, real(v00[c]), w1 * v00[3 + c]), h1 * fma(w0, real(v01[c]), w1 * v01[3 + c])) * scene.sky_scale);
}

// the density, over [0, 1]^2 of the table (a = 0: its first node), that places of the map are drawn with: its luminance by the sine of the polar
// angle at the nodes, between them bilinear (Mitsuba's Hierarchical2D of the envmap)
FN real sky_density(const Scene &scene, real a, real b) {
    const int W = scene.sky_width, H = scene.sky_height;
    a *= W - 1, b *= H - 1;
    const int i = between(int(a), 0, W - 2), j = between(int(b), 0, H - 2);
    const real w1 = a - i, w0 = 1 - w1, h1 = b - j, h0 = 1 - h1;
    const float *v = scene.sky_node + size_t(j) * W + i;
    return fma(h0, fma(w0, real(v[0]), w1 * v[1]), h1 * fma(w0, real(v[W]), w1 * v[W + 1]));
}

// where a direction of the world lies on the map, and how much smaller a piece of the map is than its solid angle
FN void sky_place(const Scene &scene, vec d, real &a, real &b, real &measure) {
    const vec local = rotated(scene.sky_turn + 9, d);
    a = atan2(local.x, -local.z) / (2 * PI), b = acos(between(local.y, -1_r, 1_r)) / PI;
    measure = 1 / (sqrt(most(sqr(local.x) + sqr(local.z), sqr(real(5.9604644775390625e-8)))) * 2 * sqr(PI));
}

// the radiance that arrives against d from outside the scene, where nothing is in the way: of the environment, 0 without one
FN void escaped(const Scene &scene, vec d, float *L) {
    L[0] = L[1] = L[2] = 0;
    if (scene.sky_light < 0) return;
    if (scene.light[size_t(scene.sky_light) * L_COLUMNS + L_KIND] == SKY_FLAT) return colour(scene, scene.glow + size_t(scene.sky_light) * G_COLUMNS + G_RADIANCE, -1, 0, 0, L);
    real a, b, measure;
    sky_place(scene, d, a, b, measure);
    sky_at(scene, a, b, L);
}

// the radiance that an emitter's surface sends towards ``to`` (a direction of the world, away from it): Mitsuba's area light shines from the
// side of its shading normal
FN void emitted(const Scene &scene, const Surface &x, vec to, float *L) {
    L[0] = L[1] = L[2] = 0;
    if (x.light < 0 || !(dot(to, x.n) > 0)) return;
    colour(scene, scene.glow + size_t(x.light) * G_COLUMNS + G_RADIANCE, scene.light[size_t(x.light) * L_COLUMNS + L_MAP], x.u, x.v, L);
}

struct Lit {
    vec d;                  // a unit direction of the world from the point towards an emitter
    real distance;          // to the emitter's point; FAR for the environment
    real pdf;               // the density per solid angle that d was drawn with, the choice of the emitter included; 0: nothing was drawn
    float L[3];             // the radiance that arrives from there if nothing is in the way (visibility is not tested here: ``reaches``)
    int light;
};

// the first of n rising shares that lies above r, and r as a number of [0, 1) within it
FN int chosen(const float *share, int n, real &r) {
    int low = 0, high = n - 1;
    for (int step = 0; low < high && step < 32; ++step) {
        const int k = (low + high) / 2;
        if (share[k] > r) high = k; else low = k + 1;
    }
    const real below = low ? real(share[low - 1]) : 0_r, width = share[low] - below;
    r = width > 0 ? between((r - below) / width, 0_r, real(.99999994)) : real(.5);
    return low;
}

// a place t of [0, 1] with a density in proportion to a + (b - a) t
FN real slanted(real r, real a, real b) { return a + b > 0 ? between(r * (a + b) / (a + sqrt(most(fma(r, b * b - a * a, a * a), 0_r))), 0_r, 1_r) : r; }

// A direction drawn from p towards the emitter ``light`` by two numbers in [0, 1): of an area light a point uniformly on its triangles, of an environment
// map in proportion to its luminance, as Mitsuba draws them (the numbers map to other points than Mitsuba's, the densities are the same). chance: the probability
// that it was this emitter.
FN Lit towards_one(const Scene &scene, vec p, int light, real chance, real r1, real r2) {
    Lit out = {vec{0, 0, 1}, FAR, 0, {0, 0, 0}, light};
    const int *row = scene.light + size_t(out.light) * L_COLUMNS;
    const float *glow = scene.glow + size_t(out.light) * G_COLUMNS;
    if (row[L_KIND] == AREA) {
        const int triangle = chosen(scene.chance + row[L_FIRST], row[L_TRIANGLES], r1);
        const real t = root(1 - r1);
        const Surface y = surface(scene, Hit{0, -1, scene.shape[size_t(row[L_SHAPE]) * S_COLUMNS + S_FIRST] + triangle, 1 - t, t * r2});
        const vec way = y.p - p;
        const real square = dot(way, way), cosine = -dot(way, y.n) / sqrt(square);
        if (!(cosine > 0) || !(square > 0)) return out;
        out.distance = sqrt(square), out.d = (1 / out.distance) * way, out.pdf = chance * square / (cosine * glow[G_AREA]);
        colour(scene, glow + G_RADIANCE, row[L_MAP], y.u, y.v, out.L);
    } else if (row[L_KIND] == SKY_FLAT) {
        const real z = 1 - 2 * r1, r = root(1 - z * z);
        out.d = vec{r * cos(2 * PI * r2), r * sin(2 * PI * r2), z}, out.pdf = chance / (4 * PI);
        colour(scene, glow + G_RADIANCE, -1, 0, 0, out.L);
    } else {
        const int W = scene.sky_width, H = scene.sky_height, j = chosen(scene.sky_row, H - 1, r1), i = chosen(scene.sky_cell + size_t(j) * (W - 1), W - 1, r2);
        const float *v = scene.sky_node + size_t(j) * W + i;
        const real y = slanted(r1, real(v[0]) + v[1], real(v[W]) + v[W + 1]), x = slanted(r2, fma(y, real(v[W]) - v[0], real(v[0])), fma(y, real(v[W + 1]) - v[1], real(v[1])));
        const real a = (i + x) / (W - 1), b = (j + y) / (H - 1), around = a + real(.5) / (W - 1), theta = b * PI, phi = around * 2 * PI, sine = sin(theta);
        out.d = rotated(scene.sky_turn, vec{sine * sin(phi), cos(theta), -sine * cos(phi)});
        out.pdf = chance * sky_density(scene, a, b) / (most(sine, real(5.9604644775390625e-8)) * 2 * sqr(PI));
        sky_at(scene, around, b, out.L);
    }
    return out;
}

// What an emitter can bring to the point p if nothing is in the way, for a choice among several: an estimate, by the middle of a light. sun: 0, or the share of the environment's light that is asked for alone (its sun)
FN real pull(const Scene &scene, vec p, int k, real sun) {
    const float4 at = ((const float4 *)scene.lamp)[2 * size_t(k)], way_out = ((const float4 *)scene.lamp)[2 * size_t(k) + 1];
    if (way_out.w < 0) return at.w * (sun > 0 ? 4 * sun : 1_r);
    const vec way = p - vec{at.x, at.y, at.z}, n = {way_out.x, way_out.y, way_out.z};
    const real square = dot(way, way);
    const real facing = most(dot(n, way) / sqrt(most(square, real(1e-30))), 0_r) + real(.25) * most(1 - norm(n), 0_r);         // (of a closed lamp a quarter of its area faces every side)
    return at.w * facing / most(square + way_out.w, real(1e-30));
}

// The probabilities with which the emitters are drawn at a point: among 2 to CHOICE of them by what each can bring (pull), and by ``base`` (stride: from one light to the next) in one case of five, so that none is
// left out; else ``base`` alone, which is Mitsuba's G_CHANCE, or SkyLight.chance. (Nothing is kept of them but their sum: an array here cost a camera ray more than its shadow ray)
constexpr int CHOICE = 16;
struct Choice {
    const Scene &scene;
    const float *base;
    int stride;
    real sun, total;                        // total 0: base alone
    vec p;
    FN Choice(const Scene &scene, const float *base, int stride, real sun, vec p) : scene(scene), base(base), stride(stride), sun(sun), total(0), p(p) {
        int many = 0;
        if (scene.lights > CHOICE || scene.lights < 2 || !scene.lamp) return;          // (no lamps: the gate looks at the tables before there is a scene)
        for (int k = 0; k < scene.lights; ++k) if (base[k * stride] > 0) total += pull(scene, p, k, sun), ++many;
        if (many < 2 || !(total > 0) || !isfinite(total)) total = 0;
    }
    FN real of(int k) const {
        const real even = base[k * stride];
        return total > 0 && even > 0 ? real(.8) * pull(scene, p, k, sun) / total + real(.2) * even : even;
    }
    FN int pick(real &r, real &chance) const {              // the light that the number r chooses, its probability, and r as a number of [0, 1) once more within its share (Mitsuba's sample_emitter_direction uses it again); -1: none
        int light = -1;
        for (int k = 0; k < scene.lights && k < 4096; ++k) {
            const real own = of(k);
            if (!(own > 0)) continue;
            if (light >= 0) r -= chance;
            light = k, chance = own;
            if (r < own) break;
        }
        if (light >= 0) r = between(r / chance, 0_r, real(.99999994));
        return light;
    }
};
FN Choice choice(const Scene &scene, vec p) { return Choice(scene, scene.glow + G_CHANCE, G_COLUMNS, 0, p); }

// A direction drawn from p towards the emitters. pick, r1, r2: three numbers in [0, 1): one for the emitter (Choice), two for a point of it (towards_one). With two numbers the first one is used again within the
// emitter's share: two numbers that are stratified then cover the emitters and their points together.
FN Lit towards(const Scene &scene, vec p, real pick, real r1, real r2) {
    real chance = 0;
    const int light = choice(scene, p).pick(pick, chance);
    return light < 0 ? Lit{vec{0, 0, 1}, FAR, 0, {0, 0, 0}, -1} : towards_one(scene, p, light, chance, r1, r2);
}
FN Lit towards(const Scene &scene, vec p, real r1, real r2) {
    real chance = 0;
    const int light = choice(scene, p).pick(r1, chance);
    return light < 0 ? Lit{vec{0, 0, 1}, FAR, 0, {0, 0, 0}, -1} : towards_one(scene, p, light, chance, r1, r2);
}

// The density per solid angle with which ``towards`` draws, from the point ``from``, the direction of a ray that was found another way: one that
// ended on the surface x (0 unless x is an emitter that faces the point), and one that left the scene along d. For multiple importance sampling.
FN real towards_density(const Scene &scene, const Choice &all, const Surface &x, vec from) {
    if (x.light < 0) return 0;
    const vec way = x.p - from;
    const real square = dot(way, way), cosine = -dot(way, x.n) / sqrt(square);
    return cosine > 0 ? all.of(x.light) * square / (cosine * scene.glow[size_t(x.light) * G_COLUMNS + G_AREA]) : 0;
}
FN real towards_density(const Scene &scene, const Surface &x, vec from) { return x.light < 0 ? 0_r : towards_density(scene, choice(scene, from), x, from); }
FN real towards_density(const Scene &scene, vec d, vec from) {
    if (scene.sky_light < 0) return 0;
    const real chance = choice(scene, from).of(scene.sky_light);
    if (scene.light[size_t(scene.sky_light) * L_COLUMNS + L_KIND] == SKY_FLAT) return chance / (4 * PI);
    real a, b, measure;
    sky_place(scene, d, a, b, measure);
    a -= real(.5) / (scene.sky_width - 1);
    return chance * sky_density(scene, a - floor(a), b - floor(b)) * measure;
}

}   // namespace tracer
