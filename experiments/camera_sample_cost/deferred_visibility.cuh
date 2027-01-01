// Separate visibility classification. The producer writes only an existing
// read-record index and an emitter number; address coordinates are read here.
struct VisibilityData {
    const int *labels;
    const float *box;
    int lights;
};

struct ShadowList {
    int *entry, *count;
};

FN bool meets_movers(const float *box, const float4 &a, const float4 &b) {
    if (!box) return false;
    const float o[3] = {a.x, a.y, a.z}, d[3] = {b.x, b.y, b.z};
    float start = 0, end = a.w;
    for (int i = 0; i < 3; ++i) {
        if (fabsf(d[i]) < 1e-20f) {
            if (o[i] < box[i] || o[i] > box[i + 3]) return false;
            continue;
        }
        const float x = (box[i] - o[i]) / d[i], y = (box[i + 3] - o[i]) / d[i];
        start = fmaxf(start, fminf(x, y));
        end = fminf(end, fmaxf(x, y));
    }
    return start <= end;
}

FN int classify(const VisibilityData &V, const Records &R, int tag, const float4 &a, const float4 &b) {
    if (tag < 0) return 0;
    const int row = tag >> 4, light = tag & 15, patch = R.patch[row];
    if (patch < 0) return 0;
    const float *q = R.q + 4 * size_t(row);
    const int u = between(int(q[0] * CELL_SIDE), 0, CELL_SIDE - 1);
    const int v = between(int(q[1] * CELL_SIDE), 0, CELL_SIDE - 1);
    const int label = V.labels[((size_t(patch) * CELL_SIDE + u) * CELL_SIDE + v) * V.lights + light];
    return label && !meets_movers(V.box, a, b) ? label : 0;
}

FN void shadow_at(const Scene &scene, const Waiting &W, Sums sums, unsigned k, const float4 &a, const float4 &b) {
    const vec o = {a.x, a.y, a.z}, d = {b.x, b.y, b.z};
    const int pixel = __float_as_int(b.w);
    const bool taken = pixel < 0, open = passes(scene.world, o, d, 0, a.w, taken ? unsigned(MOVING) : unsigned(ALL));
    if (taken ? !open && passes(scene.world, o, d, 0, a.w, STANDING) : open)
        add(sums.direct + 3 * size_t(taken ? -1 - pixel : pixel), W.light + 3 * size_t(k));
}

KERNEL shadow_fused(unsigned n, Scene scene, Waiting waiting, Sums sums, Records records, VisibilityData visibility) {
    LANE(n);
    if (int(lane) >= waiting.count[0] || int(lane) >= waiting.room) return;
    const float4 a = ((const float4 *)waiting.from)[lane], b = ((const float4 *)waiting.along)[lane];
    const int label = classify(visibility, records, waiting.tag[lane], a, b);
    if (label == 1)
        add(sums.direct + 3 * size_t(__float_as_int(b.w)), waiting.light + 3 * size_t(lane));
    else if (!label)
        shadow_at(scene, waiting, sums, lane, a, b);
}

// Audit predictions against the actual shadow query. This kernel is only run
// on held-out images, outside the timing measurement.
KERNEL audit_shadow(unsigned n, Scene scene, Waiting waiting, Records records,
                    VisibilityData visibility, int *ledger) {
    LANE(n);
    const int count = waiting.count[0];
    if (count > waiting.room || int(lane) >= count) return;
    const int tag = waiting.tag[lane];
    if (tag < 0) return;
    const float4 a = ((const float4 *)waiting.from)[lane], b = ((const float4 *)waiting.along)[lane];
    const int label = classify(visibility, records, tag, a, b);
    if (!label) return;
    const bool open = passes(scene.world, vec{a.x, a.y, a.z}, vec{b.x, b.y, b.z}, 0, a.w, ALL);
    atomicAdd(ledger + 2 * (label - 1) + int(open != (label == 1)), 1);
}

#ifndef RAYS
// Compact indices only, without copying geometric or radiometric payloads.
// Use one global reservation for the remaining rays in each 256-lane block.
KERNEL classify_shadow(unsigned n, Waiting waiting, Sums sums, Records records,
                       VisibilityData visibility, ShadowList list) {
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = lane < n && int(lane) < waiting.count[0] && int(lane) < waiting.room;
    bool trace = false;
    if (active) {
        const float4 a = ((const float4 *)waiting.from)[lane], b = ((const float4 *)waiting.along)[lane];
        const int label = classify(visibility, records, waiting.tag[lane], a, b);
        if (label == 1)
            add(sums.direct + 3 * size_t(__float_as_int(b.w)), waiting.light + 3 * size_t(lane));
        trace = label == 0;
    }
    const int warp = threadIdx.x / 32, thread = threadIdx.x % 32;
    const unsigned mask = __ballot_sync(0xffffffffu, trace);
    __shared__ int count[8], offset;
    if (!thread) count[warp] = __popc(mask);
    __syncthreads();
    if (!threadIdx.x) {
        int total = 0;
        for (int k = 0; k < 8; ++k) {
            const int add = count[k];
            count[k] = total;
            total += add;
        }
        offset = total ? atomicAdd(list.count, total) : 0;
    }
    __syncthreads();
    if (trace) {
        const int rank = __popc(mask & ((1u << thread) - 1));
        list.entry[offset + count[warp] + rank] = int(lane);
    }
}
#endif

KERNEL shadow_indexed(unsigned n, Scene scene, Waiting waiting, Sums sums, ShadowList list) {
    LANE(n);
    if (int(lane) >= list.count[0]) return;
    const unsigned k = list.entry[lane];
    const float4 a = ((const float4 *)waiting.from)[k], b = ((const float4 *)waiting.along)[k];
    shadow_at(scene, waiting, sums, k, a, b);
}
