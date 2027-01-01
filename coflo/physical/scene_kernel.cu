// The kernels of coflo.physical.scene_kernel itself: what its capability gate measures a scene with, what the tests compare with Mitsuba, and two
// whole ones to start from: ``direct`` (a ray, its hit, the light that arrives there straight from the emitters) and ``addressed`` (a ray, its hit,
// the carrier's address of the hit). Those that trace rays are launched by ray_kernel(program, name), the others as program.name.
#include "scene_kernel.cuh"
#include "../geometry/mesh_address.cuh"

using namespace tracer;

FN void put(float *to, vec a) { to[0] = float(a.x), to[1] = float(a.y), to[2] = float(a.z); }

// ---------------------------------------------------------------------------------------------------- rays
// what the rays from o along d meet first, up to ``far``: which [n, 6] (shape, triangle of the shape, material, light, carrier surface, flags; all -1:
// nothing) and where [n, 20] (distance, point, normal of the triangle, shading normal and tangents s, t, uv, the weights of the hit). oriented: the
// surface as tracer::face leaves it for the ray
KERNEL meets(unsigned n, Scene scene, const float *o, const float *d, float far, int oriented, int *which, float *where) {
    LANE(n);
    const Hit hit = nearest(scene.world, read3(o + 3 * size_t(lane)), read3(d + 3 * size_t(lane)), 0, far);
    int *w = which + 6 * size_t(lane);
    float *x = where + 20 * size_t(lane);
    for (int k = 0; k < 6; ++k) w[k] = -1;
    for (int k = 0; k < 20; ++k) x[k] = 0;
    x[0] = float(hit.t);
    if (hit.prim < 0) return;
    Surface s = surface(scene, hit);
    if (oriented) face(s, read3(d + 3 * size_t(lane)));
    w[0] = s.shape, w[1] = s.prim, w[2] = s.material, w[3] = s.light, w[4] = s.surface, w[5] = s.flags;
    put(x + 1, s.p), put(x + 4, s.ng), put(x + 7, s.n), put(x + 10, s.s), put(x + 13, s.t);
    x[16] = float(s.u), x[17] = float(s.v), x[18] = float(hit.u), x[19] = float(hit.v);
}

// whether nothing lies on o + s d, 0 < s < far (a number each)
KERNEL free_ways(unsigned n, Scene scene, const float *o, const float *d, const float *far, bool *free) {
    LANE(n);
    free[lane] = passes(scene.world, read3(o + 3 * size_t(lane)), read3(d + 3 * size_t(lane)), 0, far[lane]);
}

// The light that the rays from o along d (unit) see at their first hit without a further bounce: what the hit emits, and what it reflects of the
// light that comes straight from the emitters, estimated ``samples`` times by a direction drawn towards them and by one drawn from the material, each
// with its share by the power heuristic. A ray that meets nothing sees the environment. L [n, 3].
KERNEL direct(unsigned n, Scene scene, const float *o, const float *d, int samples, unsigned seed, float *L) {
    LANE(n);
    const vec from = read3(o + 3 * size_t(lane)), way = read3(d + 3 * size_t(lane));
    float *out = L + 3 * size_t(lane), light[3], value[3];
    const Hit hit = nearest(scene.world, from, way, 0, FAR);
    if (hit.prim < 0) return escaped(scene, way, out);
    const Surface x = surface(scene, hit);
    const vec wi = to_local(x, -1 * way);
    emitted(scene, x, -1 * way, out);
    for (int k = 0; k < samples && k < 4096; ++k) {
        // towards the emitters
        const Lit lit = towards(scene, x.p, uniform(lane, 6 * k, seed), uniform(lane, 6 * k + 1, seed), uniform(lane, 6 * k + 2, seed));
        if (lit.pdf > 0) {
            const real other = eval_pdf(scene, x.material, x.u, x.v, wi, to_local(x, lit.d), value);
            if (value[0] + value[1] + value[2] > 0 && reaches(scene, x, lit.d, lit.distance))
                for (int c = 0; c < 3; ++c) out[c] += float(value[c] * lit.L[c] / lit.pdf * (sqr(lit.pdf) / (sqr(lit.pdf) + sqr(other))) / samples);
        }
        // from the material
        const Scattered drawn = sample(scene, x.material, x.u, x.v, wi, uniform(lane, 6 * k + 3, seed), uniform(lane, 6 * k + 4, seed), uniform(lane, 6 * k + 5, seed));
        if (!(drawn.pdf > 0)) continue;
        const vec to = to_world(x, drawn.wo);
        const Hit next = nearest(scene.world, leave(x, to), to, 0, FAR);
        real other;
        if (next.prim < 0) other = towards_density(scene, to, x.p), escaped(scene, to, light);
        else {
            const Surface y = surface(scene, next);
            other = towards_density(scene, y, x.p), emitted(scene, y, -1 * to, light);
        }
        for (int c = 0; c < 3; ++c) out[c] += float(drawn.weight[c] * light[c] * (sqr(drawn.pdf) / (sqr(drawn.pdf) + sqr(other))) / samples);
    }
}

// the first hit of the rays from o along d and its address on the carrier, in one launch: patch (-1: no carrier surface was met; -2: one whose
// address is left to SurfaceCarrier.address_by_charts: a surface that is neither a mesh with a chart of tables nor a rectangle), direction bin, q [n, 4],
// cosine, and of every hit the carrier's surface and its triangle
KERNEL addressed(unsigned n, Scene scene, MeshCharts charts, const float *o, const float *d, long long *patch, long long *bin, double *q, double *cosine, int *surface_prim) {
    LANE(n);
    const vec from = read3(o + 3 * size_t(lane)), way = read3(d + 3 * size_t(lane));
    const Hit hit = nearest(scene.world, from, way, 0, FAR);
    patch[lane] = -1, surface_prim[2 * size_t(lane)] = -1;
    if (hit.prim < 0) return;
    const Surface x = surface(scene, hit);
    surface_prim[2 * size_t(lane)] = x.surface, surface_prim[2 * size_t(lane) + 1] = x.prim;
    if (x.surface < 0) return;
    atlas::Address a;
    patch[lane] = -2;
    if (!atlas::located(charts, x.surface, x.prim, atlas::D3{x.p.x, x.p.y, x.p.z}, atlas::D3{-way.x, -way.y, -way.z}, a)) return;
    patch[lane] = a.patch, bin[lane] = a.bin, cosine[lane] = a.cosine;
    for (int k = 0; k < 4; ++k) q[4 * size_t(lane) + k] = a.q[k];
}

// the work of a path's vertex, for its time: a ray, the surface at its hit, and its material for the direction back and one other; sum [n]
KERNEL vertex(unsigned n, Scene scene, const float *o, const float *d, const float *to, float *sum) {
    LANE(n);
    const vec way = read3(d + 3 * size_t(lane));
    const Hit hit = nearest(scene.world, read3(o + 3 * size_t(lane)), way, 0, FAR);
    sum[lane] = 0;
    if (hit.prim < 0) return;
    const Surface x = surface(scene, hit);
    float value[3];
    eval(scene, x.material, x.u, x.v, to_local(x, -1 * way), to_local(x, read3(to + 3 * size_t(lane))), value);
    sum[lane] = value[0] + value[1] + value[2];
}

// Light inside the body of a medium, from where it enters to where it leaves, as tracing.medium_walk_surface follows it: isotropic scattering, a free way drawn for one of the colours in proportion to what they carry and
// weighted by the balance heuristic; an opaque object that stands in the medium scatters as a diffuse one, on the sides on which its material does. shape: the medium's. from, way [n, 3]: where the light enters, and along what.
// where, to [n, 3]: where it leaves and along what; flux [n, 3]: what is left of it if it has met anything inside (0: it has crossed without a collision, was absorbed, or is still inside after ``steps`` events); prim: the
// triangle that it leaves through, -1: it does not leave. first: the number of the first lane
KERNEL wander(unsigned n, Scene scene, int shape, const float *from, const float *way, int steps, unsigned first, unsigned seed, float *where, float *to, float *flux, int *prim) {
    LANE(n);
    const size_t at = 3 * size_t(lane);
    const unsigned id = first + lane;
    const float *matter = scene.matter + size_t(scene.shape[size_t(shape) * S_COLUMNS + S_MATERIAL]) * F_COLUMNS, *sigma = matter + F_N, *albedo = matter + F_DIFFUSE;
    const real step = matter[F_ALPHA];
    vec w = read3(way + at), p = read3(from + at) + step * w;
    float beta[3] = {1, 1, 1};
    bool met = false;
    prim[lane] = -1;
    for (int c = 0; c < 3; ++c) flux[at + c] = where[at + c] = to[at + c] = 0;
    for (int k = 0; k < steps; ++k) {
        const Hit hit = nearest(scene.world, p, w, 0, FAR);
        if (hit.prim < 0) return;
        const Surface x = surface(scene, hit);
        const bool back = dot(x.ng, w) > 0, foreign = x.shape != shape;
        if (!back && !foreign) return;                          // (from outside: the way began off the body)
        const float u = uniform(id, 4 * k, seed), sum = beta[0] + beta[1] + beta[2];
        const int by = u * sum < beta[0] ? 0 : u * sum < beta[0] + beta[1] ? 1 : 2;
        const real length = -real(log(most(1 - uniform(id, 4 * k + 1, seed), 1e-12f))) / sigma[by];
        const bool collides = length < hit.t;
        float left[3], all = 0;
        for (int c = 0; c < 3; ++c) left[c] = float(exp(-sigma[c] * (collides ? length : hit.t))) * (collides ? sigma[c] : 1.f), all += beta[c] / sum * left[c];
        for (int c = 0; c < 3; ++c) beta[c] *= left[c] / most(all, 1e-30f);
        const float r1 = uniform(id, 4 * k + 2, seed), r2 = uniform(id, 4 * k + 3, seed);
        if (collides) {
            for (int c = 0; c < 3; ++c) beta[c] *= albedo[c];
            const real z = 1 - 2 * r1, r = root(1 - z * z);
            p = p + length * w, w = vec{r * real(cos(2 * PI * r2)), r * real(sin(2 * PI * r2)), z}, met = true;
            continue;
        }
        if (!foreign) {
            put(where + at, x.p), put(to + at, w), prim[lane] = x.prim;
            if (met) for (int c = 0; c < 3; ++c) flux[at + c] = beta[c];
            return;
        }
        const int *row = scene.material + size_t(x.material) * M_COLUMNS;
        if (row[M_KIND] != DIFFUSE || x.light >= 0 || (back && !(row[M_FLAGS] & BOTH_SIDES))) return;
        const float *colour = scene.matter + size_t(x.material) * F_COLUMNS + F_DIFFUSE;
        for (int c = 0; c < 3; ++c) beta[c] *= colour[c];
        if (!(beta[0] + beta[1] + beta[2] > 0)) return;
        const vec normal = back ? -1 * x.ng : x.ng, side = unit(fabs(normal.x) > real(.7) ? vec{-normal.z, 0, normal.x} : vec{0, normal.z, -normal.y}), other = cross(normal, side);
        const real r = root(r1);
        w = unit(r * real(cos(2 * PI * r2)) * side + r * real(sin(2 * PI * r2)) * other + root(1 - r1) * normal), p = x.p + step * normal, met = true;
    }
}

// ---------------------------------------------------------------------------------------------------- materials, emitters, numbers
// of the material[lane] at uv[lane], for the directions wi, wo of its frame: f cos(wo) [n, 3], the density of wo given wi [n], Mitsuba's diffuse
// reflectance [n, 3]
KERNEL responses(unsigned n, Scene scene, const int *material, const float *uv, const float *wi, const float *wo, float *value, float *density, float *reflectance) {
    LANE(n);
    const size_t k = lane;
    density[k] = float(eval_pdf(scene, material[k], uv[2 * k], uv[2 * k + 1], read3(wi + 3 * k), read3(wo + 3 * k), value + 3 * k));
    diffuse_reflectance(scene, material[k], uv[2 * k], uv[2 * k + 1], read3(wi + 3 * k), reflectance + 3 * k);
}

// directions drawn from the material[lane] at uv[lane] for wi, with the numbers r [n, 3]: wo [n, 3], weight [n, 3], density [n], from its glossy part [n]
KERNEL scatters(unsigned n, Scene scene, const int *material, const float *uv, const float *wi, const float *r, int light, float *wo, float *weight, float *density, bool *shiny) {
    LANE(n);
    const size_t k = lane;
    const Scattered s = sample(scene, material[k], uv[2 * k], uv[2 * k + 1], read3(wi + 3 * k), r[3 * k], r[3 * k + 1], r[3 * k + 2], light != 0);
    put(wo + 3 * k, s.wo);
    for (int c = 0; c < 3; ++c) weight[3 * k + c] = s.weight[c];
    density[k] = float(s.pdf), shiny[k] = s.glossy;
}

// a texture at uv [n, 2]: rgb [n, 3]
KERNEL texels(unsigned n, Scene scene, int which, const float *uv, float *rgb) {
    LANE(n);
    texture(scene, which, uv[2 * size_t(lane)], uv[2 * size_t(lane) + 1], rgb + 3 * size_t(lane));
}

// the radiance from outside the scene against d [n, 3], and the density with which ``towards`` draws d
KERNEL skies(unsigned n, Scene scene, const float *d, const float *from, float *L, float *density) {
    LANE(n);
    escaped(scene, read3(d + 3 * size_t(lane)), L + 3 * size_t(lane));
    density[lane] = float(towards_density(scene, read3(d + 3 * size_t(lane)), from ? read3(from + 3 * size_t(lane)) : vec{0, 0, 0}));
}

// the probabilities with which the emitters are drawn at the points p [n, 3]: by [n, lights]
KERNEL choices(unsigned n, Scene scene, const float *p, float *by) {
    LANE(n);
    const Choice c = choice(scene, read3(p + 3 * size_t(lane)));
    for (int k = 0; k < scene.lights; ++k) by[size_t(lane) * scene.lights + k] = float(c.of(k));
}

// directions drawn from the points p [n, 3] towards the emitters with the numbers r [n, 3]: d [n, 3], radiance [n, 3], (density, distance) [n, 2], the light [n]
KERNEL glows(unsigned n, Scene scene, const float *p, const float *r, float *d, float *L, float *density_distance, int *light) {
    LANE(n);
    const size_t k = lane;
    const Lit lit = towards(scene, read3(p + 3 * k), r[3 * k], r[3 * k + 1], r[3 * k + 2]);
    put(d + 3 * k, lit.d);
    for (int c = 0; c < 3; ++c) L[3 * k + c] = lit.L[c];
    density_distance[2 * k] = float(lit.pdf), density_distance[2 * k + 1] = float(least(lit.distance, real(3e38))), light[k] = lit.light;
}

// what the rays from o along d (unit) find of the emitters: the radiance towards o [n, 3] and the density with which ``towards`` draws d at o [n]
KERNEL found(unsigned n, Scene scene, const float *o, const float *d, float *L, float *density) {
    LANE(n);
    const vec from = read3(o + 3 * size_t(lane)), way = read3(d + 3 * size_t(lane));
    const Hit hit = nearest(scene.world, from, way, 0, FAR);
    if (hit.prim < 0) {
        escaped(scene, way, L + 3 * size_t(lane));
        density[lane] = float(towards_density(scene, way, from));
        return;
    }
    const Surface x = surface(scene, hit);
    emitted(scene, x, -1 * way, L + 3 * size_t(lane));
    density[lane] = float(towards_density(scene, x, from));
}

// the numbers of the lanes first .. first + n in a dimension, for a seed
KERNEL numbers(unsigned n, unsigned first, unsigned dimension, unsigned seed, float *out) {
    LANE(n);
    out[lane] = uniform(first + lane, dimension, seed);
}
