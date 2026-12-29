// The shapes of a scene that move, as boxes of the world: for whoever keeps what was found past the shapes that stand, and asks the moving ones only where one can be in the way (KernelScene.moving_boxes).
#pragma once
#include "kernel.cuh"

// Whether the way from a along d (unit), up to ``far``, meets one of the boxes [movers, 6] (least and largest) of the shapes that move
struct Movers { const float *boxes; int count; };
struct Slabs {                                  // a way, as a box asks for it
    float x[3], e[3], far;
    FN Slabs(vec a, vec d, float far) : x{float(a.x), float(a.y), float(a.z)}, e{1 / (fabsf(d.x) < 1e-20f ? 1e-20f : float(d.x)), 1 / (fabsf(d.y) < 1e-20f ? 1e-20f : float(d.y)), 1 / (fabsf(d.z) < 1e-20f ? 1e-20f : float(d.z))}, far(far) {}
    FN bool meet(const float *box) const {
        float near = 0, end = far;
        for (int j = 0; j < 3; ++j) {
            const float t0 = (box[j] - x[j]) * e[j], t1 = (box[j + 3] - x[j]) * e[j];
            near = most(near, least(t0, t1)), end = least(end, most(t0, t1));
        }
        return near <= end;
    }
};
FN bool on_its_way(const Movers &m, vec a, vec d, float far) {
    const Slabs way(a, d, far);
    for (int k = 0; k < m.count; ++k) if (way.meet(m.boxes + 6 * k)) return true;
    return false;
}

// The same past the bodies of a scene (KernelScene.body_boxes), for a way between two things of one of them: its own boxes do not count. The boxes of the shapes that stand (kind 1) come behind the first ``moving`` ones
struct Bodies { const float *boxes; const int *kind; int count, moving; };
FN int beside(const Bodies &m, int own) { return own == 1 ? m.moving : m.count; }          // how many of them to ask
FN bool on_its_way(const Bodies &m, int own, vec a, vec d, float far) {
    const Slabs way(a, d, far);
    for (int k = 0, n = beside(m, own); k < n; ++k) if (m.kind[k] != own && way.meet(m.boxes + 6 * k)) return true;
    return false;
}
