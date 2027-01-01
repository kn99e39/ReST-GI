// One eligibility test per receiver cell and emitter. The supplied box bounds
// every finite segment connecting the padded receiver and emitter bounds.
KERNEL cache_visibility(unsigned n, const int *labels, const float *bundles,
                        const float *movers, int count, int *cached) {
    LANE(n);
    cached[lane] = 0;
    const int label = labels[lane];
    const float *b = bundles + 6 * size_t(lane);
    if (!label || !(b[0] <= b[3])) return;
    for (int k = 0; k < count; ++k) {
        const float *m = movers + 6 * size_t(k);
        if (b[0] <= m[3] && b[3] >= m[0] && b[1] <= m[4] && b[4] >= m[1] && b[2] <= m[5] && b[5] >= m[2]) return;
    }
    cached[lane] = label;
}
