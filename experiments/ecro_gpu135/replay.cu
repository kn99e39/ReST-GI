// Build the per-lane ordered event queue from the existing compact event tape.
extern "C" __global__ void queue_index(
    const long long* samples, const long long* ends, int* slots,
    long long rows, long long lanes, int rounds) {
    const long long event = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (event >= rows) return;
    int first = 0, last = rounds;
    while (first < last) {
        const int middle = first + (last - first) / 2;
        if (event < ends[middle]) last = middle;
        else first = middle + 1;
    }
    slots[(long long)first * lanes + samples[event]] = (int)event;
}

// One CUDA lane owns continuation throughput up to its original terminal event.
// Geometry, TIR and the learned factors are supplied by the existing operators.
extern "C" __global__ void queue_replay(
    const int* slots, const double* attenuation, const double* weights,
    double* transmitted, double* terminal, long long lanes, int rounds) {
    const long long lane = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    double red = weights[2 * lane + 1], green = red, blue = red;
    const double reflection = weights[2 * lane];
    transmitted[3 * lane] = reflection;
    transmitted[3 * lane + 1] = reflection;
    transmitted[3 * lane + 2] = reflection;
    for (int order = 1; order < rounds; ++order) {
        const long long event = slots[(long long)order * lanes + lane];
        if (event < 0) break;
        red *= attenuation[3 * event];
        green *= attenuation[3 * event + 1];
        blue *= attenuation[3 * event + 2];
        const double wt = weights[2 * event + 1];
        transmitted[3 * event] = red * wt;
        transmitted[3 * event + 1] = green * wt;
        transmitted[3 * event + 2] = blue * wt;
        const double wr = weights[2 * event];
        red *= wr;
        green *= wr;
        blue *= wr;
    }
    terminal[3 * lane] = red;
    terminal[3 * lane + 1] = green;
    terminal[3 * lane + 2] = blue;
}
