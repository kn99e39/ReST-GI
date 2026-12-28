// The shapes of a scene that move, as boxes of the world: for whoever keeps what was found past the shapes that stand, and asks the moving ones only where one can be in the way (KernelScene.moving_boxes).
#pragma once
#include "kernel.cuh"

// Whether the way from a along d (unit), up to ``far``, meets one of the boxes [movers, 6] (least and largest) of the shapes that move
struct Movers { const float *boxes; int count; };
FN bool on_its_way(const Movers &m, vec a, vec d, float far) {
    const float x[3] = {float(a.x), float(a.y), float(a.z)}, e[3] = {1 / (fabsf(d.x) < 1e-20f ? 1e-20f : float(d.x)), 1 / (fabsf(d.y) < 1e-20f ? 1e-20f : float(d.y)), 1 / (fabsf(d.z) < 1e-20f ? 1e-20f : float(d.z))};
    for (int k = 0; k < m.count; ++k) {
        const float *box = m.boxes + 6 * k;
        float near = 0, end = far;
        for (int j = 0; j < 3; ++j) {
            const float t0 = (box[j] - x[j]) * e[j], t1 = (box[j + 3] - x[j]) * e[j];
            near = most(near, least(t0, t1)), end = least(end, most(t0, t1));
        }
        if (near <= end) return true;
    }
    return false;
}
