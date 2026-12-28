// The address of hits in single precision, hit by hit: the function of hit_address.cuh for every lane. See hit_address.py.
#include "hit_address.cuh"

// triangle (as the scene counts it), the weights of its second and third corner [n, 2], direction away from the surface [n, 3] -> patch, direction bin, q [n, 4] (u, v, zz, pp); done: whether the tables answered
KERNEL met(unsigned n, HitCharts H, const int *owner, const float *pose, const int *prim, const float *weights, const float *toward, int *patch, int *bin, float *q, bool *done) {
    LANE(n);
    const float *w = weights + size_t(lane) * 2, *d = toward + size_t(lane) * 3;
    atlas::Spot a;
    done[lane] = atlas::met(H, pose + size_t(owner[prim[lane]]) * 12, prim[lane], w[0], w[1], vec{d[0], d[1], d[2]}, a);
    if (!done[lane]) return;
    for (int k = 0; k < 4; ++k) q[size_t(lane) * 4 + k] = a.q[k];
    patch[lane] = a.patch, bin[lane] = a.bin;
}
