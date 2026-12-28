// Numbers of the device into memory of the host that is pinned (cuda_kernel.Told): written by a kernel, they do not queue for the device's copy engine, in which the copies of all streams stand in one line.
#include "kernel.cuh"

KERNEL tell_numbers(unsigned n, const int *from, int *to) { LANE(n); to[lane] = from[lane]; }
KERNEL tell_bytes(unsigned n, const unsigned char *from, unsigned char *to) { LANE(n); to[lane] = from[lane]; }
