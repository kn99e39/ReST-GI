// Rays that bring light to the lobed patches of a split state one by one (coflo.transport.single_rays): written by whoever finds them, brought to the numbers of the patches by lobes.cu (``bring``).
#pragma once
#include "../physical/kernel.cuh"

struct Singles {
    int *patch, *bin;                       // [room]: where it arrives, and the direction bin that it comes from
    float *place;                           // [room, 4]: where on the patch (u, v), and where in the bin
    float *flux;                            // [room, 3]: below zero where light is taken away
    int *tally;                             // [1]: how many there are; those beyond ``room`` are not here
    int room;
};
FN void single(const Singles &s, int patch, int bin, float u, float v, float zz, float pp, float sign, const float *f) {
    const int k = atomicAdd(s.tally, 1);
    if (k >= s.room) return;
    float *q = s.place + size_t(k) * 4, *to = s.flux + size_t(k) * 3;
    s.patch[k] = patch, s.bin[k] = bin;
    q[0] = u, q[1] = v, q[2] = zz, q[3] = pp;
    for (int c = 0; c < 3; ++c) to[c] = sign * f[c];
}
