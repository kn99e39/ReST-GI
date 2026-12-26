// A sparse matrix between the nodes of two states, by the outgoing nodes that have entries. See state_matrix.py.
#include "../physical/kernel.cuh"

// target[row[k]] += the sum of share x source[column] over the entries first[k] .. first[k + 1] - 1 of that node. share: one number an entry, or one for each
// colour. A lane is a node and nobody else writes there, so the sum is the same in every run.
KERNEL gather(unsigned n, const int *row, const int *first, const int *column, const float *share, int colours, const float *source, float *target) {
    LANE(n);
    float sum[3] = {0, 0, 0};
    for (int k = first[lane], last = first[lane + 1]; k < last; ++k) {
        const float *from = source + size_t(column[k]) * 3;
        if (colours == 1) take(sum, share[k], from);
        else for (int c = 0; c < 3; ++c) sum[c] += share[size_t(k) * 3 + c] * from[c];
    }
    float *to = target + size_t(row[lane]) * 3;
    for (int c = 0; c < 3; ++c) to[c] += sum[c];
}
