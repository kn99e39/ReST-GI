// Pilot helpers appended to the DirectSource program after the Rays declaration.
// Rebin the rays already used by the Source State. Positive stationary and fresh
// contributions, and the stationary rays stopped by a mover, use the same flux.
KERNEL guide_accumulate(unsigned n, Rays rays, const int *indices, float sign,
                        int side, int lights, float *histogram) {
    LANE(n);
    if (!indices && int(lane) >= rays.tally[0]) return;
    const int k = indices ? indices[lane] : int(lane);
    const int emitter = rays.emitter[k];
    if (emitter < 0 || emitter >= lights) return;
    const int cell = rays.cell[k] >> 1;
    const int u = ((2 * (cell / side) + 1) * GUIDE_SIDE) / (2 * side);
    const int v = ((2 * (cell % side) + 1) * GUIDE_SIDE) / (2 * side);
    const size_t row = (size_t(rays.patch[k]) * GUIDE_SIDE + u) * GUIDE_SIDE + v;
    const float *flux = rays.flux + 3 * size_t(k);
    atomicAdd(histogram + row * lights + emitter,
              sign * (.212671f * flux[0] + .715160f * flux[1] + .072169f * flux[2]));
}

// As in tracer::Choice, reserve one fifth of the probability for the base
// emitter distribution. If a row loses support to float rounding, let the
// camera use its existing sampler there.
KERNEL guide_pack(unsigned n, const float *histogram, const float *base,
                  int lights, float *cdf) {
    LANE(n);
    const float *weights = histogram + size_t(lane) * lights;
    float *out = cdf + size_t(lane) * lights;
    float sum = 0, base_sum = 0;
    int last = -1;
    for (int i = 0; i < lights; ++i) {
        if (base[i] <= 0) continue;
        sum += fmaxf(weights[i], 0.f);
        base_sum += base[i];
        last = i;
    }
    if (!(sum > 0) || !isfinite(sum) || last < 0) {
        out[lights - 1] = -1;
        return;
    }
    float cumulative = 0;
    bool supported = true;
    for (int i = 0; i < lights; ++i) {
        const float before = cumulative;
        if (base[i] > 0) {
            cumulative += .8f * fmaxf(weights[i], 0.f) / sum + .2f * base[i] / base_sum;
            cumulative = i == last ? 1.f : fminf(cumulative, 1.f);
            supported &= cumulative > before;
        }
        out[i] = cumulative;
    }
    if (!supported) out[lights - 1] = -1.f;
}
