// The sky's light on the patches (coflo.transport.sky_map), as a kernel reads it.
#pragma once
#include "../physical/sky_light.cuh"

enum { SKY_NODES = 7, SKY_BLOCKS = 12 };        // sky_map.NODES, BLOCKS

struct SkyMap {
    const float *node;                          // [patches, SKY_NODES^2, 3]: irradiance at the nodes of a patch, corner to corner, bilinear between them (null: there is no map)
    const float *block;                         // [patches, SKY_BLOCKS^2, 3]: what the blocks of a patch have beside that, bilinear between their middles
    const float *cosine;                        // [patches]: the cosine at which that light arrives, in the mean
    const unsigned char *parted, *apart;        // [patches]: whether something stands on the patch and cuts it into parts; [patches, side^2]: the cells that are not of the chosen one,
                                                // for which the map does not speak
    const float *view;                          // [patches, fields]: the shares of the sky's fields in the light of a patch (sky_light.cuh, from_sky)
    const unsigned char *taken;                 // [patches]: 1 where the map is that past the shapes that stand and moving ones take some of that light: whoever reads it asks by a ray how much (null: nowhere)
    int side, fields;
};

// whether the map of a patch speaks for the place (u, v)
FN bool holds(const SkyMap &M, long long patch, float u, float v) {
    if (!M.parted[patch]) return true;
    const int i = between(int(u * M.side), 0, M.side - 1), j = between(int(v * M.side), 0, M.side - 1);
    return !M.apart[(size_t(patch) * M.side + i) * M.side + j];
}

// the weights of a place t of [0, 1] between the middles of n equal parts of it (before the first middle and behind the last one: that of the end)
struct Middles {
    int k;
    float f;
    FN Middles(float t, int n) {
        const float x = between(t * n - .5f, 0.f, n - 1.f);
        k = least(int(x), n - 2), f = x - k;
    }
};

// irradiance of the sky at the place (u, v) of a patch
FN void sky_on(const float *node, const float *block, float u, float v, float *E) {
    const Between a(u * (SKY_NODES - 1), SKY_NODES), b(v * (SKY_NODES - 1), SKY_NODES);
    E[0] = E[1] = E[2] = 0;
    for (int k = 0; k < 4; ++k) take(E, a.weight(k >> 1) * b.weight(k & 1), node + 3 * ((a.k + (k >> 1)) * SKY_NODES + b.k + (k & 1)));
    if (!block) return;
    const Middles c(u, SKY_BLOCKS), d(v, SKY_BLOCKS);
    for (int k = 0; k < 4; ++k) take(E, (k >> 1 ? c.f : 1 - c.f) * (k & 1 ? d.f : 1 - d.f), block + 3 * ((c.k + (k >> 1)) * SKY_BLOCKS + d.k + (k & 1)));
    for (int c = 0; c < 3; ++c) E[c] = fmaxf(E[c], 0.f);
}
FN void sky_on(const SkyMap &M, long long patch, float u, float v, float *E) {
    sky_on(M.node + size_t(patch) * (SKY_NODES * SKY_NODES * 3), M.block + size_t(patch) * (SKY_BLOCKS * SKY_BLOCKS * 3), u, v, E);
}
