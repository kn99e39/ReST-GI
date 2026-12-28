// The environment in two parts (coflo.physical.sky_light): the sun, the places of it that are brighter than a level, and the sky, all the rest. For kernels whose
// source includes the scene (scene_kernel.cuh). A direction belongs to one part or the other by the radiance that arrives from there (tracer::escaped) and by nothing else, so
// two estimates of the two parts add up to one of the whole, however and by whomever each is made.
//
//     const Lit lit = tracer::towards_sun(scene, K, p, pick, r1, r2);           // as tracer::towards, with the sun in the environment's place
//     tracer::sun_density(scene, K, d)                                          // .. and the density of that for a direction that was found another way
//     tracer::from_sky(scene, K, view, r1, r2, d, L)                            // a direction of the sky, drawn from what a patch sees of it
#pragma once
#include "scene_kernel.cuh"

struct SkyLight {
    const float *chance;                        // [lights]: the probability that towards_sun draws towards each: as G_CHANCE, the environment's for its sun (0 where it has none)
    const int *sun;                             // [suns]: the cells of the map that hold places of the sun, by their numbers row after row
    const float *sun_share;                     // [suns]: the share of their light up to and with each
    const unsigned char *marked;                // [(height - 1) (width - 1)]: whether a cell is one of them
    const float *node;                          // [height, width]: the density of the sky's directions at the map's nodes: as Scene.sky_node, with no more luminance than ``level``
    const float *cell;                          // [height - 1, width - 1]: in a row of a field, the share of its cells up to and with each
    const float *row;                           // [down across, tall]: in a field, the share of its rows of cells up to and with each
    const float *mass;                          // [down across]: the integral of ``node`` over a field (over the whole map 1)
    const float *turn;                          // [2, 3, 3]: Scene.sky_turn, or no turn for an environment without a map
    int suns, across, down, tall;               // the map in down x across fields; the most rows of cells that a field has
    int width, height;                          // nodes of the map
    float sun_total, level;                     // the share of the environment's light that the sun's cells send; the luminance above which a place is the sun's
};

namespace tracer {

FN bool above(const SkyLight &K, const float *L) { return .212671f * L[0] + .715160f * L[1] + .072169f * L[2] > K.level; }      // (Mitsuba's luminance)

// the first cell of the k-th of ``fields`` equal parts of n cells: cell c belongs to the part c fields / n, rounded down
FN int first_of(int k, int fields, int n) { return int(((long long)k * n + fields - 1) / fields); }

// a density over the map that is bilinear between its nodes, at a place of the cell (i, j)
FN real between_nodes(const float *v, int W, real x, real y) { return fma(1 - y, fma(1 - x, real(v[0]), x * v[1]), y * fma(1 - x, real(v[W]), x * v[W + 1])); }

// the direction of the place (x, y) in the cell (i, j) of a map, and how much smaller a piece of the map is than its solid angle there (sky_place)
FN vec sky_way(const float *turn, int W, int H, int i, int j, real x, real y, real &measure) {
    const real theta = (j + y) / (H - 1) * PI, phi = ((i + x) + real(.5)) / (W - 1) * 2 * PI, sine = sin(theta);
    measure = 1 / (most(sine, real(5.9604644775390625e-8)) * 2 * sqr(PI));
    return rotated(turn, vec{sine * sin(phi), cos(theta), -sine * cos(phi)});
}

// a place in the cell whose corners are the nodes v, by the density between them; r1, r2: two numbers
FN void in_cell(const float *v, int W, real r1, real r2, real &x, real &y) {
    y = slanted(r1, real(v[0]) + v[1], real(v[W]) + v[W + 1]);
    x = slanted(r2, fma(y, real(v[W]) - v[0], real(v[0])), fma(y, real(v[W + 1]) - v[1], real(v[1])));
}

// ``towards`` with the sun in place of the environment. A direction that ends on a cell of the sun but beside the sun itself brings nothing: it is the sky's.
FN Lit towards_sun(const Scene &scene, const SkyLight &K, vec p, real pick, real r1, real r2) {
    Lit out = {vec{0, 0, 1}, FAR, 0, {0, 0, 0}, -1};
    real chance = 0;
    for (int k = 0; k < scene.lights && k < 4096; ++k) {
        if (!(K.chance[k] > 0)) continue;
        chance = K.chance[k], out.light = k;
        if (pick < chance) break;
        pick -= chance;
    }
    if (out.light < 0) return out;
    if (out.light != scene.sky_light) return towards_one(scene, p, out.light, chance, r1, r2);
    const int W = scene.sky_width, H = scene.sky_height, k = K.sun[chosen(K.sun_share, K.suns, r1)], i = k % (W - 1), j = k / (W - 1);
    const float *v = scene.sky_node + size_t(j) * W + i;
    real x, y, measure;
    in_cell(v, W, r1, r2, x, y);
    out.d = sky_way(scene.sky_turn, W, H, i, j, x, y, measure);
    escaped(scene, out.d, out.L);
    if (!above(K, out.L)) out.L[0] = out.L[1] = out.L[2] = 0;
    else out.pdf = chance * between_nodes(v, W, x, y) / K.sun_total * measure;
    return out;
}

// The number that chose a light in towards_sun, once more as a number of [0, 1) (Mitsuba's sample_emitter_direction uses it again within the light's share)
FN real sun_again(const Scene &scene, const SkyLight &K, real pick) {
    real chance = 0, before = 0;
    for (int k = 0; k < scene.lights && k < 4096; ++k) {
        if (!(K.chance[k] > 0)) continue;
        if (chance > 0) before += chance;
        chance = K.chance[k];
        if (pick < before + chance) break;
    }
    return chance > 0 ? between((pick - before) / chance, 0_r, real(.99999994)) : pick;
}

// the density per solid angle with which towards_sun draws a direction that was found another way: d, which leaves the scene towards the sun; and one that ended on the
// emitter's surface x
FN real sun_density(const Scene &scene, const SkyLight &K, vec d) {
    if (scene.sky_light < 0 || !K.suns) return 0;
    const int W = scene.sky_width, H = scene.sky_height;
    real a, b, measure;
    sky_place(scene, d, a, b, measure);
    a -= real(.5) / (W - 1), a = (a - floor(a)) * (W - 1), b = b * (H - 1);
    const int i = between(int(a), 0, W - 2), j = between(int(b), 0, H - 2);
    if (!K.marked[size_t(j) * (W - 1) + i]) return 0;
    return K.chance[scene.sky_light] * between_nodes(scene.sky_node + size_t(j) * W + i, W, a - i, b - j) / K.sun_total * measure;
}
FN real sun_density(const Scene &scene, const SkyLight &K, const Surface &x, vec from) {
    if (x.light < 0) return 0;
    const real own = scene.glow[size_t(x.light) * G_COLUMNS + G_CHANCE];
    return own > 0 ? towards_density(scene, x, from) * (K.chance[x.light] / own) : 0;
}

// A direction of the sky. view: [down across], the share of a patch's light from each field of the map, up to and with each (coflo.transport.sky_map). Returns its density per
// solid angle (0: nothing was drawn) and into L the radiance that arrives from there if nothing is in the way: 0 where the direction meets the sun.
FN real from_sky(const Scene &scene, const SkyLight &K, const float *view, real r1, real r2, vec &d, float *L, int &f) {       // f: the field that it was drawn from
    const int W = K.width, H = K.height;
    f = chosen(view, K.across * K.down, r1);
    const real share = view[f] - (f ? view[f - 1] : 0.f);
    const int left = first_of(f % K.across, K.across, W - 1), right = first_of(f % K.across + 1, K.across, W - 1), top = first_of(f / K.across, K.down, H - 1), bottom = first_of(f / K.across + 1, K.down, H - 1);
    const int j = top + chosen(K.row + size_t(f) * K.tall, bottom - top, r1), i = left + chosen(K.cell + size_t(j) * (W - 1) + left, right - left, r2);
    const float *v = K.node + size_t(j) * W + i;
    real x, y, measure;
    in_cell(v, W, r1, r2, x, y);
    d = sky_way(K.turn, W, H, i, j, x, y, measure);
    if (scene.sky_width) sky_at(scene, ((i + x) + real(.5)) / (W - 1), (j + y) / (H - 1), L);      // (what ``escaped`` finds along d, without the way back to the map)
    else escaped(scene, d, L);
    if (above(K, L)) L[0] = L[1] = L[2] = 0;
    const real pdf = share * between_nodes(v, W, x, y) / K.mass[f] * measure;
    return share > 0 && K.mass[f] > 0 ? pdf : 0;
}
FN real from_sky(const Scene &scene, const SkyLight &K, const float *view, real r1, real r2, vec &d, float *L) {
    int f;
    return from_sky(scene, K, view, r1, r2, d, L, f);
}

}   // namespace tracer
