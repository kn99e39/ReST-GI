// The light that arrives at the points of the patches, onto a split incident state. See direct_source.py.
// ``arriving`` asks the light itself, on a scene that kernels can trace (coflo.physical.scene_kernel); it is launched with rays (coflo.physical.ray_kernel).
// ``arriving_apart`` asks it in two parts (coflo.physical.sky_light), and the kernels at the end make the sky's light on the patches of what the rays to the sky bring
// (coflo.transport.sky_map).
#include "../physical/scene_kernel.cuh"
#include "../physical/movers.cuh"
#include "sky_map.cuh"
#include "single_rays.cuh"

struct Light {                              // at every point of the patches, ray after ray
    const float *red, *green, *blue;        // flux
    const int *bin;                         // the direction's bin
    const float *zz, *pp;                   // .. and its place in it
    int side, rays;                         // side x side points of a patch, u index first; rays of a point
    const int *patches;                     // the patches (null: all of them)
    const int *rows;                        // .. and where each of them lies in the numbers above (null: one after the other): the launch may have asked more patches than these
    float scale;                            // what the flux counts for on its way to a state: a share of it, or -1 to take it away
};

struct State {
    int NB, S, A;                           // direction bins; spatial and angular nodes along an axis
    const int *row;                         // of a patch: from 0 on the row of a flat one; -1 - k for the k-th of the others, first ``wholes`` full ones, then the lobed ones
    int wholes;
    const int *lands;                       // of a lobed one: its row in ``apart``, or -1
    float *flat, *full;                     // [flat patches, S^2, 3], [full patches, NB, S^2, A^2, 3] (null: there are none)
    float *apart;                           // [.., NB, A^2, S^2, 3]: light on its way to the numbers of the lobed patches (SplitField.landing)
    float *moments;                         // [NP, NB, 5, 3]: flux and its first moments of u, v, zz, pp (null: not kept)
};

FN int patch_of(const Light &l, int k) { return l.patches ? l.patches[k] : k; }
FN size_t rays_of(const Light &l, int k) { return size_t(l.rows ? l.rows[k] : k) * l.side * l.side * l.rays; }      // the first of them

// the light that a patch receives, in ``side`` parts: RGB summed
KERNEL received(unsigned n, Light l, float *out) {
    LANE(n);
    const int many = l.side * l.rays;
    float sum = 0;
    for (size_t k = rays_of(l, lane / l.side) + size_t(lane % l.side) * many, end = k + many; k < end; ++k) sum += l.red[k] + l.green[k] + l.blue[k];
    out[lane] = l.scale * sum;
}

// a node of a flat patch: the points under its hat
KERNEL flat(unsigned n, Light l, State s) {
    LANE(n);
    const int nodes = s.S * s.S, k = lane / nodes, a = lane % nodes / s.S, b = lane % s.S, row = s.row[patch_of(l, k)], step = l.side / (s.S - 1);
    if (row < 0) return;
    const size_t first = rays_of(l, k);
    float sum[3] = {0, 0, 0};
    for (int i = most((a - 1) * step, 0); i < least((a + 1) * step, l.side); ++i) for (int j = most((b - 1) * step, 0); j < least((b + 1) * step, l.side); ++j) {
        const float w = (1 - fabsf((i + .5f) / step - a)) * (1 - fabsf((j + .5f) / step - b));
        for (size_t at = first + size_t(i * l.side + j) * l.rays, end = at + l.rays; at < end; ++at) sum[0] += w * l.red[at], sum[1] += w * l.green[at], sum[2] += w * l.blue[at];
    }
    float *to = s.flat + (size_t(row) * nodes + lane % nodes) * 3;
    for (int c = 0; c < 3; ++c) to[c] += l.scale * sum[c];
}

// Every point: onto the bin moments of its patch, and where the direction counts onto the direction nodes. Rays that follow each other often go the
// same way: their parts are added up as long as they stay in one bin, and in one cell of its nodes.
KERNEL lay(unsigned n, Light l, State s) {
    LANE(n);
    const int cells = l.side * l.side, cell = lane % cells, p = patch_of(l, lane / cells), other = -1 - s.row[p], SS = s.S * s.S, AA = s.A * s.A;
    const int lands = other >= s.wholes && s.lands ? s.lands[other - s.wholes] : -1, along = lands < 0 ? AA : 1, across = lands < 0 ? 1 : SS;      // one node, one direction further
    const bool full = lands >= 0 || (other >= 0 && other < s.wholes);
    if (!full && !s.moments) return;
    const float u = (cell / l.side + .5f) / l.side, v = (cell % l.side + .5f) / l.side;
    const Between x(u * (s.S - 1), s.S), y(v * (s.S - 1), s.S);
    float *state = !full ? nullptr : (lands < 0 ? s.full + size_t(other) * s.NB * (SS * AA) * 3 : s.apart + size_t(lands) * s.NB * (SS * AA) * 3);
    int bin = -1, corner = -1;                                          // of the parts at hand
    float sum[3][3], near[4][3];                                        // flux, zz and pp times flux; at the four direction nodes
    const size_t first = rays_of(l, lane / cells) + size_t(cell) * l.rays;
    for (int r = 0; r <= l.rays; ++r) {
        const size_t at = first + r;
        const bool any = r < l.rays && l.red[at] + l.green[at] + l.blue[at] > 0;
        if (!any && r < l.rays) continue;
        const Between z(any ? l.zz[at] * (s.A - 1) : 0, s.A), t(any ? l.pp[at] * (s.A - 1) : 0, s.A);
        const int next = any ? l.bin[at] : -1, node = any ? z.k * s.A + t.k : -1;
        if (full && corner >= 0 && (next != bin || node != corner))
            for (int k = 0; k < 4; ++k) for (int c = 0; c < 4; ++c)
                give(state + (size_t(bin) * (SS * AA) + ((x.k + (k >> 1)) * s.S + y.k + (k & 1)) * along + (corner + (c >> 1) * s.A + (c & 1)) * across) * 3,
                     x.weight(k >> 1) * y.weight(k & 1), near[c]);
        if (s.moments && bin >= 0 && next != bin) {
            float *to = s.moments + (size_t(p) * s.NB + bin) * 15;
            give(to, 1, sum[0]); give(to + 3, u, sum[0]); give(to + 6, v, sum[0]); give(to + 9, 1, sum[1]); give(to + 12, 1, sum[2]);
        }
        if (!any) break;
        if (next != bin || node != corner) for (int c = 0; c < 4; ++c) for (int k = 0; k < 3; ++k) near[c][k] = 0;
        if (next != bin) for (int c = 0; c < 3; ++c) for (int k = 0; k < 3; ++k) sum[c][k] = 0;
        bin = next; corner = node;
        const float f[3] = {l.scale * l.red[at], l.scale * l.green[at], l.scale * l.blue[at]};
        take(sum[0], 1, f); take(sum[1], l.zz[at], f); take(sum[2], l.pp[at], f);
        for (int c = 0; c < 4; ++c) take(near[c], z.weight(c >> 1) * t.weight(c & 1), f);
    }
}

// ---------------------------------------------------------------------------------------------------- the light, asked on a scene of kernels
struct Points {                             // the points of the patches (DirectSource)
    const float *frame;                     // [patches, cells, 9]: point, normal and tangent, in the rest frame of the patch's surface
    const float *area;                      // [patches, side]: the area of a cell, by its place along u
    const float *along;                     // [cells, 2]: the numbers of a cell, for the point on an emitter
    const float *shift;                     // [patches, 2]: .. and the shift of them for a patch
    const int *surface;                     // [patches]: the surface of a patch
    const float *pose;                      // [surfaces, 3, 4]: from the rest frames to the world
    const int *patches;                     // the patches that are asked (null: all, in their order)
    int side, rays;                         // side x side cells a patch, rays a point
    int step;                               // of step x step cells side by side one alone is asked, drawn at random, and counts for all of them
    int nz, nphi;                           // the direction bins of the carrier
    float turn, other;                      // the seed's shift of the two numbers
};

constexpr float GOLDEN[2] = {.7548776662466927f, .5698402909980532f};     // direct_source.GOLDEN

// One ray of one point of the patches: where it starts, its two numbers, and what is needed to write down what it brings
struct Asker {
    tracer::Surface x;                      // of the surface, what a shadow ray needs: the point and its side
    vec normal, t, b;
    float number[2], area;                  // area of the cell over the rays of the point
    int patch, cell;
};
FN unsigned points_of(const Points &P) { return unsigned(P.side / P.step) * unsigned(P.side / P.step); }      // that are asked, of a patch
// point: among those of the launch; ray: its number among the ``rays`` rays that the point has to the same part of the light
FN Asker asker(const Points &P, unsigned point, unsigned ray, int rays) {
    using namespace tracer;
    const unsigned cells = P.side * P.side, some = points_of(P), k = point / some, wide = P.side / P.step;
    unsigned i = (point - k * some) / wide, j = (point - k * some) % wide;
    const unsigned order = i * P.side + j;                  // (the curve through the first wide x wide cells is that of wide x wide blocks)
    Asker A;
    A.patch = P.patches ? P.patches[k] : int(k);
    if (P.step > 1) {
        const unsigned lane = unsigned(A.patch) * some + order;
        i = i * P.step + least(int(uniform(lane, 0, 7919) * P.step), P.step - 1), j = j * P.step + least(int(uniform(lane, 1, 7919) * P.step), P.step - 1);
    }
    const unsigned cell = A.cell = i * P.side + j;
    const float *f = P.frame + (size_t(A.patch) * cells + cell) * 9, *m = P.pose + size_t(P.surface[A.patch]) * 12;
    A.x.p = carried(m, read3(f)), A.x.ng = turned(m, read3(f + 3));
    A.normal = A.x.ng, A.t = turned(m, read3(f + 6)), A.b = cross(A.normal, A.t);
    for (int a = 0; a < 2; ++a) {
        float at = P.along[order * 2 + a] * rays + P.shift[size_t(A.patch) * 2 + a] + (a ? P.other : P.turn);
        if (rays > 1) at += ray * GOLDEN[a];                // the numbers of one point follow each other
        A.number[a] = fminf(at - floorf(at), 1 - 0x1p-24f);
    }
    A.area = P.area[size_t(A.patch) * P.side + cell / P.side] * (P.step * P.step) / rays;
    return A;
}

enum { NOW, STOOD, TAKEN };                 // direct_source.py. The light through the scene as it is; through the shapes that stand alone; and what the moving shapes take of that
// whether a ray from x along d counts: NOW = STOOD - TAKEN, ray by ray
FN bool counts(const Scene &scene, int light, const tracer::Surface &x, vec d, real distance) {
    using namespace tracer;
    if (light == TAKEN) return !reaches(scene, x, d, distance, MOVING) && reaches(scene, x, d, distance, STANDING);
    return reaches(scene, x, d, distance, light == STOOD ? STANDING : ALL);
}

struct Landing {                            // [lanes] each
    float *red, *green, *blue;              // flux
    int *bin;                               // the direction's bin
    float *zz, *pp;                         // .. and its place in it
};
// radiance L that was drawn with the density pdf and arrives from d at the cosine c: flux = area of the cell / rays x radiance / density x cosine; the direction's bin and
// its place in the bin (SurfaceCarrier.direction_coords)
FN void lands(const Points &P, const Asker &A, vec d, real c, const float *L, real pdf, Landing to, unsigned lane) {
    const real flux = c * A.area / pdf;
    const real z = least(c, 1_r), turns = (atan2(dot(d, A.b), dot(d, A.t)) + PI) / (2 * PI) * P.nphi;
    const real ring = between(floor(z * P.nz), 0_r, real(P.nz - 1)), sector = between(floor(turns), 0_r, real(P.nphi - 1)), low = ring / P.nz, high = (ring + 1) / P.nz;
    to.red[lane] = float(L[0] * flux), to.green[lane] = float(L[1] * flux), to.blue[lane] = float(L[2] * flux);
    to.bin[lane] = int(ring) * P.nphi + int(sector);
    to.zz[lane] = float(between((z * z - low * low) / (high * high - low * low), 0_r, 1_r)), to.pp[lane] = float(between(turns - sector, 0_r, 1_r));
}

// DirectSource._arriving for the emitters of a scene: every ray of every point of the patches asks one direction towards the emitters (tracer::towards, with the
// numbers of the recorded kernel) and whether anything is in the way (light: NOW, STOOD, TAKEN). A ray that brings nothing has flux 0 and the bin 0.
KERNEL arriving(unsigned n, Scene scene, Points P, int light, float *red, float *green, float *blue, int *bin, float *zz, float *pp) {
    LANE(n);
    using namespace tracer;
    red[lane] = green[lane] = blue[lane] = zz[lane] = pp[lane] = 0, bin[lane] = 0;
    const Asker A = asker(P, lane / P.rays, lane % P.rays, P.rays);
    const Lit lit = towards(scene, A.x.p, A.number[0], A.number[1]);
    if (!(lit.pdf > 0)) return;
    const real c = dot(lit.d, A.normal);
    if (!(c > 0) || !counts(scene, light, A.x, lit.d, lit.distance)) return;
    lands(P, A, lit.d, c, lit.L, lit.pdf, Landing{red, green, blue, bin, zz, pp}, lane);
}

// The same in two parts. The first ``suns`` rays of a point ask the sun and the emitters beside the environment, the others the sky, in directions drawn from what the patch
// sees of it: view [patches, fields], the shares of its light by the fields of the map, up to and with each. The rays are numbered through the first ones of all points, then through the
// second ones (rays that go the same way are faster side by side); where a ray's numbers are written is as in ``arriving``.
struct Halves { const float *view; int suns, points; };             // points: of the launch, on all its patches
struct Part { Asker A; tracer::Lit lit; int field; unsigned to; };  // one of its rays, and the field of the sky that it goes to (sky.across sky.down: to the sun, or to another emitter)
FN bool part_of(const Scene &scene, const SkyLight &sky, const Points &P, const Halves &h, unsigned number, Part &x) {      // whether it can bring light, if nothing is in the way
    using namespace tracer;
    const unsigned ray = number / h.points, point = number - ray * h.points;
    const bool sunwards = int(ray) < h.suns;
    x.to = point * P.rays + ray, x.field = sky.across * sky.down;
    x.A = asker(P, point, sunwards ? ray : ray - h.suns, sunwards ? h.suns : P.rays - h.suns);
    x.lit = {vec{0, 0, 1}, FAR, 0, {0, 0, 0}, -1};
    if (sunwards) x.lit = towards_sun(scene, sky, x.A.x.p, x.A.number[0], 0, x.A.number[1], true);
    else x.lit.pdf = from_sky(scene, sky, h.view + size_t(x.A.patch) * (sky.across * sky.down), x.A.number[0], x.A.number[1], x.lit.d, x.lit.L, x.field);
    return x.lit.pdf > 0 && x.lit.L[0] + x.lit.L[1] + x.lit.L[2] > 0 && dot(x.lit.d, x.A.normal) > 0;
}
// found: null, or [patches of the scene, fields + 1]: set where a patch gets light from a field (the last: from the sun and the other emitters)
KERNEL arriving_apart(unsigned n, Scene scene, SkyLight sky, Points P, int light, Halves h, unsigned char *found, float *red, float *green, float *blue, int *bin, float *zz, float *pp) {
    LANE(n);
    Part x;
    const bool bright = part_of(scene, sky, P, h, lane, x);
    red[x.to] = green[x.to] = blue[x.to] = zz[x.to] = pp[x.to] = 0, bin[x.to] = 0;
    if (!bright || !counts(scene, light, x.A.x, x.lit.d, x.lit.distance)) return;
    if (found) found[size_t(x.A.patch) * (sky.across * sky.down + 1) + x.field] = 1;
    lands(P, x.A, x.lit.d, dot(x.lit.d, x.A.normal), x.lit.L, x.lit.pdf, Landing{red, green, blue, bin, zz, pp}, x.to);
}

// What the moving shapes take of the light past the shapes that stand, asked only where one of them can be in the way. First of patches and fields: a patch from which light has come (found) can lose some if the cone from
// its ball (ball [patches, 4], in the rest frame of its surface) towards the field meets the box of a moving shape. way [fields + 1, 4]: the middle of a field, and the tangent of the angle to its farthest corner (below zero: from
// everywhere). can [patches, 2]: from the sky; from the sun
KERNEL shaded(unsigned n, Points P, int fields, const float *ball, const float *way, const unsigned char *found, Movers m, unsigned char *can) {
    LANE(n);
    const int patch = lane / (fields + 1), f = lane % (fields + 1);
    if (!found[lane]) return;
    unsigned char *to = can + 2 * size_t(patch) + (f == fields);
    const float *b = ball + 4 * size_t(patch), *w = way + 4 * f, *pose = P.pose + size_t(P.surface[patch]) * 12;
    const vec o = tracer::carried(pose, tracer::read3(b)), d = tracer::read3(w);
    if (w[3] < 0) { *to = 1; return; }
    for (int k = 0; k < m.count; ++k) {
        const float *box = m.boxes + 6 * k, x[3] = {float(o.x), float(o.y), float(o.z)};
        float far = 0;
        for (int j = 0; j < 3; ++j) far += (fmaxf(fabsf(box[j] - x[j]), fabsf(box[j + 3] - x[j]))) * (fmaxf(fabsf(box[j] - x[j]), fabsf(box[j + 3] - x[j])));
        const float more = b[3] + sqrtf(far) * w[3];                        // (the cone is no wider than this where it leaves the box behind)
        const float wide[6] = {box[0] - more, box[1] - more, box[2] - more, box[3] + more, box[4] + more, box[5] + more};
        if (on_its_way(Movers{wide, 1}, o, d, 1e30f)) { *to = 1; return; }
    }
}
// .. then ray by ray: those that meet a box are listed (tally: how many). The light of all rays of the launch is set to nothing
KERNEL picked(unsigned n, Scene scene, SkyLight sky, Points P, Halves h, const unsigned char *can, Movers m, float *red, float *green, float *blue, int *list, int *tally) {
    LANE(n);
    const unsigned ray = lane / h.points, point = lane - ray * h.points, to = point * P.rays + ray, k = point / points_of(P);
    red[to] = green[to] = blue[to] = 0;
    if (!can[2 * size_t(P.patches ? P.patches[k] : int(k)) + (int(ray) < h.suns)]) return;
    Part x;
    if (part_of(scene, sky, P, h, lane, x) && on_its_way(m, x.A.x.p, x.lit.d, x.lit.distance)) list[atomicAdd(tally, 1)] = lane;
}
KERNEL taken_apart(unsigned n, Scene scene, SkyLight sky, Points P, Halves h, const int *list, int first, const int *tally, float *red, float *green, float *blue, int *bin, float *zz, float *pp) {
    LANE(n);
    if (int(lane) + first >= tally[0]) return;
    Part x;
    if (!part_of(scene, sky, P, h, list[first + lane], x) || !counts(scene, TAKEN, x.A.x, x.lit.d, x.lit.distance)) return;
    lands(P, x.A, x.lit.d, dot(x.lit.d, x.A.normal), x.lit.L, x.lit.pdf, Landing{red, green, blue, bin, zz, pp}, x.to);
}

// ---------------------------------------------------------------------------------------------------- the sky's light on the patches (coflo.transport.sky_map)
// What the patches P.patches get of every field of the sky: ``per`` rays from points of the patch drawn at random into the field, and the light that they bring as a mean over the
// colours; to it ``open`` times what they would bring with nothing in the way. kinds: the shapes that can be in the way. weight [patches of the launch, fields].
KERNEL looking(unsigned n, Scene scene, SkyLight sky, Points P, int per, float open, unsigned seed, int kinds, float *weight) {
    LANE(n);
    using namespace tracer;
    const int fields = sky.across * sky.down, f = lane % fields, k = lane / fields, patch = P.patches ? P.patches[k] : k, cells = P.side * P.side, W = sky.width, H = sky.height;
    const int left = first_of(f % sky.across, sky.across, W - 1), right = first_of(f % sky.across + 1, sky.across, W - 1);
    const int top = first_of(f / sky.across, sky.down, H - 1), bottom = first_of(f / sky.across + 1, sky.down, H - 1);
    const float *m = P.pose + size_t(P.surface[patch]) * 12;
    float sum = 0;
    for (int s = 0; s < per && s < 4096; ++s) {
        const int cell = least(int(uniform(lane, 3 * s, seed) * cells), cells - 1);
        real r1 = (s + uniform(lane, 3 * s + 1, seed)) / per, r2 = uniform(lane, 3 * s + 2, seed);
        const int j = top + chosen(sky.row + size_t(f) * sky.tall, bottom - top, r1), i = left + chosen(sky.cell + size_t(j) * (W - 1) + left, right - left, r2);
        const float *v = sky.node + size_t(j) * W + i, *at = P.frame + (size_t(patch) * cells + cell) * 9;
        real x, y, measure;
        in_cell(v, W, r1, r2, x, y);
        const vec d = sky_way(sky.turn, W, H, i, j, x, y, measure);
        Surface from;
        from.p = carried(m, read3(at)), from.ng = turned(m, read3(at + 3));
        const real c = dot(d, from.ng), pdf = between_nodes(v, W, x, y) * measure;             // (within the field: over its mass, which comes back below)
        if (!(c > 0) || !(pdf > 0)) continue;
        float L[3];
        escaped(scene, d, L);
        if (above(sky, L)) continue;
        const float light = float((L[0] + L[1] + L[2]) / 3 * c / pdf);
        sum += light * (open + (light > 0 && reaches(scene, from, d, FAR, kinds) ? 1.f : 0.f));
    }
    weight[lane] = sum * sky.mass[f] / per;
}

// how far it is from a point of a patch (f: its points) to the next one along u (s = side) or along v (s = 1), k: its place on that axis; 0 where there is none
FN real stride(const float *f, int cell, int k, int s, int side) {
    if (k < 0 || k + 1 >= side) return 0;
    const float *a = f + cell * 9;
    return norm(tracer::read3(a + s * 9) - tracer::read3(a));
}
// Whether something stands between a point of a patch and the next one along u, and the next one along v (a wall that the patch goes on behind, an object that lies on it): cut [patches of
// the launch, cells, 3]. The way goes a little above the surface. Points that do not follow each other on the surface (on a patch of several pieces: the way is more than three times as long as those
// before and behind it; across an edge) are taken for neighbours with nothing in between. And, third, whether something is close above the point, by a quarter of the patch's size: the wall behind a
// picture, the table under a cup. kinds: of the shapes of these kinds.
KERNEL ways(unsigned n, Scene scene, Points P, int kinds, unsigned char *cut) {
    LANE(n);
    using namespace tracer;
    const int cells = P.side * P.side, k = lane / (3 * cells), cell = lane / 3 % cells, which = lane % 3, i = cell / P.side, j = cell % P.side, patch = P.patches ? P.patches[k] : k;
    const int i2 = i + (which == 0), j2 = j + (which == 1);
    const float *f = P.frame + size_t(patch) * cells * 9, *a = f + cell * 9, *m = P.pose + size_t(P.surface[patch]) * 12;
    cut[lane] = 0;
    if (which == 2) {
        const real step = sqrt(real(P.area[size_t(patch) * P.side + i]));
        const vec up = turned(m, read3(a + 3));
        if (step > 0) cut[lane] = !passes(scene.world, carried(m, read3(a)) + real(.1) * step * up, up, 0, real(.25) * P.side * step, kinds);
        return;
    }
    if (i2 >= P.side || j2 >= P.side || !(P.area[size_t(patch) * P.side + i] > 0) || !(P.area[size_t(patch) * P.side + i2] > 0)) return;
    const float *b = f + (i2 * P.side + j2) * 9;
    const real size = sqrt(real(P.area[size_t(patch) * P.side + i]) + P.area[size_t(patch) * P.side + i2]);        // (of two cells)
    const vec from = carried(m, read3(a) + real(.1) * size * read3(a + 3)), to = carried(m, read3(b) + real(.1) * size * read3(b + 3)), way = to - from;
    const real length = norm(way);
    if (!(length > 0) || dot(read3(a + 3), read3(b + 3)) < real(.5)) return;
    const int s = which ? 1 : P.side, place = which ? j : i;
    const real beside = most(stride(f, cell - s, place - 1, s, P.side), stride(f, cell + s, place + 1, s, P.side));
    if (beside > 0 && stride(f, cell, place, s, P.side) > 3 * beside) return;
    cut[lane] = !passes(scene.world, from, (1 / length) * way, 0, length, kinds);
}

// The cells of a patch as bits: a row of them (along v) in a number, MOST_ROWS rows at most
typedef unsigned long long Row;
enum { MOST_ROWS = 48 };
// all cells that can be reached from the cells x of a row along it; open: whether the way from a cell to the next one is
FN Row spread(Row x, Row open) {
    Row p = open << 1, g = x;
    for (int s = 1; s < 64; s *= 2) g |= p & (g << s), p &= p << s;
    p = open;
    for (int s = 1; s < 64; s *= 2) g |= p & (g >> s), p &= p >> s;
    return g;
}

// Whether the cuts of a patch of the launch are others than those kept for it (all: they count as others); they are then kept in their place. A lane compares four of them
KERNEL other(unsigned n, Points P, const unsigned char *cut, unsigned char *kept, int all, unsigned char *is) {
    LANE(n);
    const int each = P.side * P.side * 3, k = int(lane) * 4 / each, patch = P.patches ? P.patches[k] : k;
    const int now = ((const int *)cut)[lane], *was = (const int *)(kept + size_t(patch) * each) + (lane - size_t(k) * each / 4);
    if (now != *was) *(int *)was = now;
    else if (!all) return;
    is[k] = 1;
}

struct Parts {
    unsigned char *apart, *parted;              // [patches, cells]: 1 for the cells that are not of the chosen part; [patches]: whether there are any
};

// The parts of a patch, cells that hang together, and the one that its map is made of: that with the most cells that have nothing close above them, for a picture on a wall may hide more of a patch
// than it leaves (where all cells of all parts have, the largest). within: the parts among the shapes that stand alone (null: there are no such): the part is then one of the part chosen there
// other: null, or whether a patch is cut otherwise than when its parts were found: the others keep them
KERNEL parts_of(unsigned n, Points P, const unsigned char *cut, Parts within, Parts out, const unsigned char *other) {
    LANE(n);
    if (other && !other[lane]) return;
    const int side = P.side, cells = side * side, patch = P.patches ? P.patches[lane] : int(lane);
    const unsigned char *c = cut + size_t(lane) * cells * 3, *beside = within.apart && within.parted[patch] ? within.apart + size_t(patch) * cells : nullptr;
    unsigned char *to = out.apart + size_t(patch) * cells;
    Row down[MOST_ROWS], along[MOST_ROWS], open[MOST_ROWS], left[MOST_ROWS], best[MOST_ROWS], x[MOST_ROWS], cuts = 0;    // open ways to the next row, and along the row; cells with nothing close
                                                                                                                        // above; cells of no part yet; the part that is chosen
    const Row full = side < 64 ? (Row(1) << side) - 1 : ~Row(0);
    int chosen = 0, most_open = -1, rest = 0;               // cells of the chosen part, and those of them with nothing close above; cells of no part yet
    for (int i = 0; i < side; ++i) {
        Row u = 0, v = 0, w = 0, x = 0;
        for (int j = 0; j < side; ++j) u |= Row(c[3 * (i * side + j)] != 0) << j, v |= Row(c[3 * (i * side + j) + 1] != 0) << j, w |= Row(c[3 * (i * side + j) + 2] != 0) << j;
        if (beside) for (int j = 0; j < side; ++j) x |= Row(beside[i * side + j] != 0) << j;
        cuts |= u | v | x, left[i] = ~x & full, down[i] = ~u & full, along[i] = ~v & (full >> 1) & left[i] & (left[i] >> 1), open[i] = ~w & full, best[i] = 0;
        rest += __popc(unsigned(left[i])) + __popc(unsigned(left[i] >> 32));
    }
    if (!cuts) {
        if (out.parted[patch]) {
            out.parted[patch] = 0;
            for (int k = 0; k < cells; ++k) to[k] = 0;
        }
        return;
    }
    while (rest) {
        int first = 0;
        while (!left[first]) ++first;
        for (int i = 0; i < side; ++i) x[i] = 0;
        x[first] = left[first] & (~left[first] + 1);
        for (bool changed = true; changed;) {
            changed = false;
            for (int i = 0; i < side; ++i) {
                const Row y = spread(x[i] | (i ? x[i - 1] & down[i - 1] : 0), along[i]) & left[i];
                changed |= y != x[i], x[i] = y;
            }
            for (int i = side - 1; i >= 0; --i) {
                const Row y = spread(x[i] | (i + 1 < side ? x[i + 1] & down[i] : 0), along[i]) & left[i];
                changed |= y != x[i], x[i] = y;
            }
        }
        int count = 0, clear = 0;
        for (int i = 0; i < side; ++i) {
            const Row y = x[i] & open[i];
            count += __popc(unsigned(x[i])) + __popc(unsigned(x[i] >> 32)), clear += __popc(unsigned(y)) + __popc(unsigned(y >> 32)), left[i] &= ~x[i];
        }
        rest -= count;
        if (clear > most_open || (clear == most_open && count > chosen)) {
            chosen = count, most_open = clear;
            for (int i = 0; i < side; ++i) best[i] = x[i];
        }
        if (rest <= most_open) break;                       // (what is left cannot have more)
    }
    for (int k = 0; k < cells; ++k) to[k] = !(best[k / side] >> (k % side) & 1);
    out.parted[patch] = chosen < cells;
}

FN float grey(const float *x) { return (x[0] + x[1] + x[2]) / 3; }
// how much is kept of something whose square is ``square``, where noise of the variance v is in it and ``far`` standard deviations of that are taken for noise
FN float kept(float square, float v, float far) { return square > 0 ? fmaxf(0.f, 1 - far * far * v / square) : 0.f; }

enum { BOXES = SKY_NODES - 1, BOX = 29 };       // a box: the cells between four neighbouring nodes. Its row: at its four corners (weights bilinear between them) the irradiance (RGB) and the
                                                // second moment of what one ray says of it (the mean over the colours); the irradiance of its four blocks (RGB); the light times its cosine
enum { HELD = 20 };                             // .. and of a box of a patch in parts, what of it belongs to the largest one: at the corners the sum of the weights, of their squares, and of the weights
                                                // times the cells' places along u and v; the cells of the blocks

// own [HELD] of the box (a, b) of a patch in parts += what its cell at the place (i, j) has, one that belongs to the chosen part
FN void corners(float *own, int a, int b, int i, int j, int step) {
    const float x = (i + .5f) / step, y = (j + .5f) / step;
    for (int c = 0; c < 4; ++c) {
        const float w = (c >> 1 ? x : 1 - x) * (c & 1 ? y : 1 - y);
        own[c] += w, own[4 + c] += w * w, own[8 + c] += w * (a + x) / BOXES, own[12 + c] += w * (b + y) / BOXES;
    }
    own[16 + (i >= step / 2) * 2 + (j >= step / 2)] += 1;
}
// What one ray to the sky brings to its box: of the light one (RGB, by the area of its cell) at the place (i, j) of the box, cosine of its direction, with ``skies`` such rays a cell
template <class Add> FN void to_box(float *sum, const float *one, int i, int j, int step, float cosine, float skies, Add add) {
    const float x = (i + .5f) / step, y = (j + .5f) / step, mean = grey(one);
    for (int c = 0; c < 4; ++c) {
        const float w = (c >> 1 ? x : 1 - x) * (c & 1 ? y : 1 - y);
        for (int k = 0; k < 3; ++k) add(sum + 4 * c + k, w * one[k]);
        add(sum + 4 * c + 3, w * skies * mean * mean);
    }
    for (int k = 0; k < 3; ++k) add(sum + 16 + 3 * ((i >= step / 2) * 2 + (j >= step / 2)) + k, one[k]);
    add(sum + 28, mean * cosine);
}
FN float cosine_of(int bin, float zz, int nz, int nphi) {                       // of a direction, from its bin and its place there
    const float low = float(bin / nphi) / nz, high = low + 1.f / nz;
    return sqrtf(low * low + zz * (high * high - low * low));
}

// All that the maps need of the rays to the sky, in one pass over them: box [patches of the launch, BOXES^2, BOX], sums over the cells. The first ``suns`` rays of a point are left out. On a
// patch in parts the cells beside the chosen one are left out too. add: box is that of all patches, and the sums are added to what it has
KERNEL boxes_of(unsigned n, Light l, Points P, Parts parts, int suns, int add, float *box) {
    LANE(n);
    const int all = BOXES * BOXES, k = lane / all, a = lane % all / BOXES, b = lane % BOXES, step = l.side / BOXES, patch = patch_of(l, k);
    const unsigned char *apart = parts.parted[patch] ? parts.apart + size_t(patch) * l.side * l.side : nullptr;
    float sum[BOX];
    for (int c = 0; c < BOX; ++c) sum[c] = 0;
    for (int i = 0; i < step; ++i) {
        const float area = P.area[size_t(patch) * P.side + a * step + i];
        if (area > 0) for (int j = 0; j < step; ++j) {
            const int cell = (a * step + i) * l.side + b * step + j;
            const size_t at = rays_of(l, k) + size_t(cell) * l.rays;
            if (apart && apart[cell]) continue;
            for (int r = suns; r < l.rays; ++r) {
                const float one[3] = {l.red[at + r] / area, l.green[at + r] / area, l.blue[at + r] / area};
                if (grey(one) > 0) to_box(sum, one, i, j, step, cosine_of(l.bin[at + r], l.zz[at + r], P.nz, P.nphi), l.rays - suns, [](float *to, float x) { *to += x; });
            }
        }
    }
    const size_t to = add ? size_t(patch) * all + lane % all : size_t(lane);
    for (int c = 0; c < BOX; ++c) box[to * BOX + c] = sum[c] + (add ? box[to * BOX + c] : 0.f);
}

// The sums of one patch: box [BOXES^2, BOX], held [BOXES^2, HELD] (read where the patch is in parts alone); skies: how many rays to the sky a point had
struct Sums { const float *box, *held; bool whole; int side; float skies; };

// The irradiance of a patch as a plane over (u, v): plane [3, 3], its value in the middle and its slopes, as far as they stand out of their noise. Of a patch in parts its mean alone.
// Returns the mean cosine of the light
FN float plane_of(const Sums &s, float far, float *plane) {
    float cells = s.whole ? s.side * s.side : 0;
    const float *row = s.box;
    if (!s.whole) for (int k = 0; k < BOXES * BOXES; ++k) for (int c = 0; c < 4; ++c) cells += s.held[k * HELD + c];
    float m[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, second = 0, lean = 0;
    for (int k = 0; k < BOXES * BOXES; ++k, row += BOX) {
        for (int c = 0; c < 4; ++c) {                       // (a place in the box is the corners' places by the same weights)
            const float u = float(k / BOXES + (c >> 1)) / BOXES - .5f, v = float(k % BOXES + (c & 1)) / BOXES - .5f;
            take(m[0], 1 / cells, row + 4 * c), take(m[1], u / cells, row + 4 * c), take(m[2], v / cells, row + 4 * c), second += row[4 * c + 3] / cells;
        }
        lean += row[28] / cells;
    }
    const float spread = (1 - 1 / cells) / 12, first = grey(m[0]), v = fmaxf(second - first * first, 0.f) / (cells * s.skies);     // spread: the mean square of a place from the middle
    for (int k = 0; k < 3; ++k) {
        const float keep = !k ? 1.f : s.whole ? kept(grey(m[k]) * grey(m[k]), v * spread, far) / spread : 0.f;
        for (int c = 0; c < 3; ++c) plane[3 * k + c] = m[k][c] * keep;
    }
    return first > 0 ? between(lean / first, .05f, 1.f) : 1.f;
}
FN void on_plane(const float *plane, float u, float v, float *E) { for (int c = 0; c < 3; ++c) E[c] = plane[c] + (u - .5f) * plane[3 + c] + (v - .5f) * plane[6 + c]; }

// What the light has beside the plane around the node (a, b): to [6], the mean under the node's hat (RGB), the variance of what one ray says there, that of the mean, and whether there is
// anything under the hat
FN void around_node(const Sums &s, const float *plane, int a, int b, float *to) {
    const int step = s.side / BOXES;
    float weight = 0, squares = 0, u = 0, v = 0, sum[4] = {0, 0, 0, 0}, flat[3];
    if (s.whole) {
        float across[2] = {0, 0}, along[2] = {0, 0}, square[2] = {0, 0};
        for (int side = 0; side < 2; ++side) for (int i = 0; i < step; ++i) {   // the weights of the cells beside the node, along one axis: their sum, that of their squares, and where they lie in the mean
            const float w = side ? 1 - (i + .5f) / step : (i + .5f) / step;
            if (side ? a < BOXES : a > 0) across[0] += w, square[0] += w * w, along[0] += w * (a + side - 1 + (i + .5f) / step) / BOXES;
            if (side ? b < BOXES : b > 0) across[1] += w, square[1] += w * w, along[1] += w * (b + side - 1 + (i + .5f) / step) / BOXES;
        }
        weight = across[0] * across[1], squares = square[0] * square[1], u = along[0] / across[0], v = along[1] / across[1];
    }
    for (int c = 0; c < 4; ++c) {                                               // the box on whose corner c the node is
        const int i = a - (c >> 1), j = b - (c & 1);
        if (i < 0 || j < 0 || i >= BOXES || j >= BOXES) continue;
        const int at = i * BOXES + j;
        for (int x = 0; x < 4; ++x) sum[x] += s.box[at * BOX + 4 * c + x];
        if (!s.whole) weight += s.held[at * HELD + c], squares += s.held[at * HELD + 4 + c], u += s.held[at * HELD + 8 + c], v += s.held[at * HELD + 12 + c];
    }
    for (int c = 0; c < 6; ++c) to[c] = 0;
    if (!(weight > .02f * step * step)) return;
    if (!s.whole) u /= weight, v /= weight;
    for (int x = 0; x < 4; ++x) sum[x] /= weight;
    on_plane(plane, u, v, flat);
    const float first = grey(sum);
    for (int c = 0; c < 3; ++c) to[c] = sum[c] - flat[c];
    to[3] = fmaxf(sum[3] - first * first, 0.f), to[4] = to[3] * squares / (weight * weight) / s.skies, to[5] = 1;
}

// The node (a, b) of the map (to [3]): the plane, and what the nodes have beside it (means [SKY_NODES^2, 6]) as far as it stands out of its noise, both looked at together with the nodes
// around. Returns the variance of what a ray says there
FN float node_kept(const float *means, const float *plane, float far, int a, int b, float *to) {
    const float *mine = means + (a * SKY_NODES + b) * 6;
    float square = 0, v = 0, r = 0, count = 0, around[3] = {0, 0, 0}, flat[3];
    for (int i = most(a - 1, 0); i <= least(a + 1, SKY_NODES - 1); ++i) for (int j = most(b - 1, 0); j <= least(b + 1, SKY_NODES - 1); ++j) {
        const float *x = means + (i * SKY_NODES + j) * 6;
        square += grey(x) * grey(x), r += x[3], v += x[4], count += x[5], take(around, 1, x);
    }
    count = fmaxf(count, 1.f);
    for (int c = 0; c < 3; ++c) around[c] /= count;
    const float keep = kept(square, v, far), *own = mine[5] > 0 ? mine : around;               // (a node that lies behind the wall goes with those around it)
    on_plane(plane, a / float(BOXES), b / float(BOXES), flat);
    for (int c = 0; c < 3; ++c) to[c] = flat[c] + keep * own[c];
    return r / count;
}

// What the light has beside the nodes in the block (a, b) of cells: to [5], the mean over the block (RGB), its variance, and whether there is anything in the block. node, ray: of the patch
FN void in_block(const Sums &s, const float *node, const float *ray, int a, int b, float *to) {
    const int half = s.side / SKY_BLOCKS, at = a / 2 * BOXES + b / 2, which = (a & 1) * 2 + (b & 1);
    const float *row = s.box + at * BOX + 16 + 3 * which;
    const float u = (a + .5f) / SKY_BLOCKS, v = (b + .5f) / SKY_BLOCKS, cells = s.whole ? float(half * half) : s.held[at * HELD + 16 + which];
    float smooth[3], noise = 0;
    for (int c = 0; c < 5; ++c) to[c] = 0;
    if (!(cells > 0)) return;
    sky_on(node, nullptr, u, v, smooth);                    // (bilinear in the block: its mean there is the value in the middle)
    for (int c = 0; c < 3; ++c) to[c] = row[c] / cells - smooth[c];
    const Between x(u * BOXES, SKY_NODES), y(v * BOXES, SKY_NODES);
    for (int c = 0; c < 4; ++c) noise += x.weight(c >> 1) * y.weight(c & 1) * ray[(x.k + (c >> 1)) * SKY_NODES + y.k + (c & 1)];
    to[3] = noise / (cells * s.skies), to[4] = 1;
}
// .. and what is kept of it (to [3]), by the blocks around; means [SKY_BLOCKS^2, 5]
FN void block_kept(const float *means, float far, int a, int b, float *to) {
    const float *mine = means + (a * SKY_BLOCKS + b) * 5;
    float square = 0, v = 0, count = 0, around[3] = {0, 0, 0};
    for (int i = most(a - 1, 0); i <= least(a + 1, SKY_BLOCKS - 1); ++i) for (int j = most(b - 1, 0); j <= least(b + 1, SKY_BLOCKS - 1); ++j) {
        const float *x = means + (i * SKY_BLOCKS + j) * 5;
        square += grey(x) * grey(x), v += x[3], count += x[4], take(around, 1, x);
    }
    count = fmaxf(count, 1.f);
    for (int c = 0; c < 3; ++c) around[c] /= count;
    const float keep = kept(square, v, far), *own = mine[4] > 0 ? mine : around;
    for (int c = 0; c < 3; ++c) to[c] = keep * own[c];
}

struct Layers {                                 // one of two maps that make up a third
    float *node, *block, *cosine;               // of all patches, as in SkyMap
    float *plane;                               // plane_of (its first three numbers: the mean over the patch), of all patches
};
// The maps of the patches, each made by one block of lanes, a step after the other. patches: of the launch (null: all). box [.., BOXES^2, BOX]: their sums (of all patches; or of those of the
// launch, ``apart_sums``). skies [patches of the scene]: how many rays to the sky a cell of the patch has, less than one where not every cell is asked (null: ``each``). which: null, or of every patch what the sums are: 0: nothing (the map stays
// as it is); 1: what the moving shapes take of the light: the map is that past the shapes that stand (stood) less this; 2: all its light
// far: standard deviations that count as noise: of the plane's slopes, at the nodes, in the blocks
KERNEL settled(unsigned n, const int *patches, int side, const float *box, int by_launch, Parts parts, const float *skies, float each, const unsigned char *which, Layers stood, float far, float far_nodes, float far_blocks, Layers out) {
#ifndef RAYS
    enum { NODES = SKY_NODES * SKY_NODES, BLOCKS = SKY_BLOCKS * SKY_BLOCKS };
    __shared__ float held[BOXES * BOXES * HELD], plane[10], means[NODES * 6], ray[NODES], mine[NODES * 3], inside[BLOCKS * 5];
    const int lane = threadIdx.x;
    const size_t p = patches ? patches[blockIdx.x] : int(blockIdx.x);
    if (which && !which[p]) return;
    const bool taken = which && which[p] == 1;
    const Sums s{box + (by_launch ? size_t(blockIdx.x) : p) * (BOXES * BOXES * BOX), held, !parts.parted[p], side, skies ? skies[p] : each};
    if (!s.whole) {
        const int step = side / BOXES;
        if (lane < BOXES * BOXES) {
            const unsigned char *apart = parts.apart + p * side * side;
            float *own = held + lane * HELD;
            for (int c = 0; c < HELD; ++c) own[c] = 0;
            for (int i = 0; i < step; ++i) for (int j = 0; j < step; ++j) if (!apart[(lane / BOXES * step + i) * side + lane % BOXES * step + j]) corners(own, lane / BOXES, lane % BOXES, i, j, step);
        }
        __syncthreads();
    }
    if (lane == 0) plane[9] = plane_of(s, far, plane);
    __syncthreads();
    if (lane < NODES) around_node(s, plane, lane / SKY_NODES, lane % SKY_NODES, means + 6 * lane);
    __syncthreads();
    if (lane < NODES) ray[lane] = node_kept(means, plane, far_nodes, lane / SKY_NODES, lane % SKY_NODES, mine + 3 * lane);
    __syncthreads();
    if (lane < BLOCKS) in_block(s, mine, ray, lane / SKY_BLOCKS, lane % SKY_BLOCKS, inside + 5 * lane);
    __syncthreads();
    if (lane < NODES) for (int c = 0; c < 3; ++c) {
        const size_t at = (p * NODES + lane) * 3 + c;
        out.node[at] = taken ? stood.node[at] - mine[3 * lane + c] : mine[3 * lane + c];
    }
    if (lane < BLOCKS) {
        float x[3];
        block_kept(inside, far_blocks, lane / SKY_BLOCKS, lane % SKY_BLOCKS, x);
        for (int c = 0; c < 3; ++c) {
            const size_t at = (p * BLOCKS + lane) * 3 + c;
            out.block[at] = taken ? stood.block[at] - x[c] : x[c];
        }
    }
    if (lane == 0) {
        const float a = taken ? grey(stood.plane + 9 * p) : 0, b = grey(plane);
        out.cosine[p] = !taken ? plane[9] : a - b > .02f * a ? between((a * stood.cosine[p] - b * plane[9]) / (a - b), .05f, 1.f) : stood.cosine[p];
        if (out.plane) for (int c = 0; c < 9; ++c) out.plane[9 * p + c] = plane[c];
    }
#endif
}

// the irradiance of the maps at places of patches (for the tests; the camera reads them in its own kernel)
KERNEL reads(unsigned n, SkyMap map, const int *patch, const float *uv, float *E) {
    LANE(n);
    sky_on(map, patch[lane], uv[2 * size_t(lane)], uv[2 * size_t(lane) + 1], E + 3 * size_t(lane));
}

// ---------------------------------------------------------------------------------------------------- rays that are kept (coflo.transport.kept_rays)
struct Rays {                                   // rays that bring light to points of patches
    float *start, *along;                       // [room, 4]: where it leaves the surface, and how far it goes; its direction (null: nobody asks for them)
    int *patch, *cell, *bin;                    // cell: twice its number on the patch, and 1 more for a ray to the sky
    float *place, *flux;                        // [room, 2]: where in the direction bin; [room, 3]
    int *tally;                                 // [1]: how many there are; those beyond ``room`` are not here
    int room;
};
// Those rays of ``arriving_apart`` that bring light, one after the other
KERNEL found_rays(unsigned n, Scene scene, SkyLight sky, Points P, int light, Halves h, Rays r) {
    LANE(n);
    using namespace tracer;
    Part x;
    if (!part_of(scene, sky, P, h, lane, x) || !counts(scene, light, x.A.x, x.lit.d, x.lit.distance)) return;
    const int k = atomicAdd(r.tally, 1);
    if (k >= r.room) return;
    float *f = r.flux + size_t(k) * 3, *q = r.place + size_t(k) * 2;
    lands(P, x.A, x.lit.d, dot(x.lit.d, x.A.normal), x.lit.L, x.lit.pdf, Landing{f, f + 1, f + 2, r.bin + k, q, q + 1}, 0);
    r.patch[k] = x.A.patch, r.cell[k] = x.A.cell * 2 + (int(x.to % unsigned(P.rays)) >= h.suns);
    if (!r.start) return;
    vec o = leave(x.A.x, x.lit.d), d = x.lit.d;         // (the shadow ray of tracer::reaches)
    real far = FAR;
    if (x.lit.distance < FAR) {
        const vec way = x.A.x.p + x.lit.distance * d - o;
        const real length = norm(way);
        d = (1 / length) * way, far = length * (1 - SHADOW);
    }
    float *a = r.start + size_t(k) * 4, *b = r.along + size_t(k) * 4;
    a[0] = float(o.x), a[1] = float(o.y), a[2] = float(o.z), a[3] = float(far);
    b[0] = float(d.x), b[1] = float(d.y), b[2] = float(d.z), b[3] = 0;
}
// the rays that meet a box of a shape that moves; and those of them (the list's from ``first`` on) that one of these shapes stops
KERNEL rays_near(unsigned n, Rays r, Movers m, int *list, int *tally) {
    LANE(n);
    const float *a = r.start + size_t(lane) * 4;
    if (on_its_way(m, tracer::read3(a), tracer::read3(r.along + size_t(lane) * 4), a[3])) list[atomicAdd(tally, 1)] = lane;
}
KERNEL rays_stopped(unsigned n, Scene scene, Rays r, const int *list, const int *tally, int first, int *stopped, int *count) {
    LANE(n);
    if (first + int(lane) >= tally[0]) return;
    const int k = list[first + lane];
    const float *a = r.start + size_t(k) * 4;
    if (!passes(scene.world, tracer::read3(a), tracer::read3(r.along + size_t(k) * 4), 0, a[3], tracer::MOVING)) stopped[atomicAdd(count, 1)] = k;
}

// Rays onto a split state, one by one: those of a list (from its entry ``first`` on, tally [1] of them), or all (list: null). sign: -1 for light that is taken away. received [NP]. The lobed patches
// take it by direction where they have a row for that (State.lands), else in ``single``. box [NP, BOXES^2, BOX]: what they bring to the maps of the sky (always added; null: nobody asks), with skies [NP] rays
// to the sky a cell; which: set to ``mark`` for the patches that get any of it. flux_alone [NP] (null: none): the patches whose rows with direction nobody reads:
// their flux and their moments alone are kept, and nothing for the maps
KERNEL deposit(unsigned n, Rays r, const int *list, const int *tally, int first, float sign, Points P, Parts parts, State s, float *received, const float *skies, float *box, unsigned char *which, int mark, Singles singles, const unsigned char *flux_alone) {
    LANE(n);
    const int place = first + int(lane);
    if (place >= tally[0] || (!list && place >= r.room)) return;
    const int k = list ? list[place] : place, p = r.patch[k], cell = r.cell[k] >> 1, i = cell / P.side, j = cell % P.side, SS = s.S * s.S, AA = s.A * s.A, row = s.row[p];
    const float *q = r.place + size_t(k) * 2, *light = r.flux + size_t(k) * 3, f[3] = {sign * light[0], sign * light[1], sign * light[2]};
    const float u = (i + .5f) / P.side, v = (j + .5f) / P.side;
    const Between x(u * (s.S - 1), s.S), y(v * (s.S - 1), s.S);
    atomicAdd(received + p, f[0] + f[1] + f[2]);
    if (which) which[p] = (unsigned char)mark;
    if (s.moments) {
        float *to = s.moments + (size_t(p) * s.NB + r.bin[k]) * 15;
        give(to, 1, f), give(to + 3, u, f), give(to + 6, v, f), give(to + 9, q[0], f), give(to + 12, q[1], f);
    }
    if (row >= 0) for (int c = 0; c < 4; ++c) give(s.flat + (size_t(row) * SS + (x.k + (c >> 1)) * s.S + y.k + (c & 1)) * 3, x.weight(c >> 1) * y.weight(c & 1), f);
    else {
        const bool whole = -1 - row < s.wholes;
        const int lands = whole ? -1 - row : s.lands ? s.lands[-1 - row - s.wholes] : -1, along = whole ? AA : 1, across = whole ? 1 : SS;          // (as in ``lay``)
        if (flux_alone && flux_alone[p]) return;
        if (lands < 0) single(singles, p, r.bin[k], u, v, q[0], q[1], sign, light);
        else {
            const Between z(q[0] * (s.A - 1), s.A), t(q[1] * (s.A - 1), s.A);
            float *state = (whole ? s.full : s.apart) + (size_t(lands) * s.NB + r.bin[k]) * (SS * AA) * 3;
            for (int c = 0; c < 4; ++c) for (int e = 0; e < 4; ++e)
                give(state + (((z.k + (e >> 1)) * s.A + t.k + (e & 1)) * across + ((x.k + (c >> 1)) * s.S + y.k + (c & 1)) * along) * 3, x.weight(c >> 1) * y.weight(c & 1) * z.weight(e >> 1) * t.weight(e & 1), f);
        }
    }
    const float area = P.area[size_t(p) * P.side + i];
    if (!box || !(r.cell[k] & 1) || !(area > 0)) return;
    if (parts.parted[p] && parts.apart[size_t(p) * P.side * P.side + cell]) return;
    const int step = P.side / BOXES;
    const float one[3] = {light[0] / area, light[1] / area, light[2] / area};
    if (grey(one) > 0) to_box(box + (size_t(p) * (BOXES * BOXES) + i / step * BOXES + j / step) * BOX, one, i % step, j % step, step, cosine_of(r.bin[k], q[0], P.nz, P.nphi), skies[p], [](float *to, float w) { atomicAdd(to, w); });
}
