// The response of a medium by a node kernel (medium_nodes.py, CompiledNodes): from the numbers of the light that arrives at the nodes of the boundary, through the matrix of the positions, to those of the light that leaves.
#include "../physical/kernel.cuh"

// x [nodes, 4] = sum over the numbers r of light [patches, R, S, 3] times tell [patches, R, 3]
KERNEL taken(unsigned n, const float *light, const float *tell, int R, int S, float *x) {
    LANE(n);
    const size_t patch = lane / S, node = lane % S;
    float sum[3] = {0, 0, 0};
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < 3; ++c) sum[c] += light[((patch * R + r) * S + node) * 3 + c] * tell[(patch * R + r) * 3 + c];
    ((float4 *)x)[lane] = float4{sum[0], sum[1], sum[2], 0};
}

// y [nodes, 4]: of every node that light leaves from, the sum over its entries first[l] .. first[l + 1] - 1 of value [.., 4] times x at their source; add: onto what is there
KERNEL moved(unsigned n, const int *first, const int *source, const float *value, const float *x, int add, float *y) {
    LANE(n);
    float4 sum = {0, 0, 0, 0};
    if (add) sum = ((const float4 *)y)[lane];
    for (int k = first[lane], last = first[lane + 1]; k < last; ++k) {
        const float4 a = ((const float4 *)x)[source[k]], v = ((const float4 *)value)[k];
        sum.x += a.x * v.x, sum.y += a.y * v.y, sum.z += a.z * v.z;
    }
    ((float4 *)y)[lane] = sum;
}

// out [patches, T, S, 3] += spread [patches, T, S, 3] times y at the node
KERNEL sent(unsigned n, const float *y, const float *spread, int T, int S, float *out) {
    LANE(n);
    const size_t patch = lane / (T * S), node = patch * S + lane % S;
    const float4 a = ((const float4 *)y)[node];
    const size_t at = 3 * size_t(lane);
    out[at] += a.x * spread[at], out[at + 1] += a.y * spread[at + 1], out[at + 2] += a.z * spread[at + 2];
}
