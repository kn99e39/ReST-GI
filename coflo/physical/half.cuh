// Numbers in half precision, for what is written for others to look at (images, what a network is told). Two of them make one word, eight one store: a row of small stores that lies apart from those of the other lanes
// costs many times what wide stores cost (what the Reconstructor is told of an image of one sample a pixel: 0.20 ms with a store a number, 0.06 with the same bytes in three).
#pragma once
#include "kernel.cuh"
#ifndef __CUDACC_RTC__                  // (for an editor, see kernel.cuh)
struct uint4 { unsigned x, y, z, w; };
struct int4 { int x, y, z, w; };
struct int2 { int x, y; };
#endif

FN unsigned short half_of(float x) { unsigned short y; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x)); return y; }
FN float of_half(unsigned short x) { float y; asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x)); return y; }
FN unsigned two(float a, float b) { return half_of(a) | unsigned(half_of(b)) << 16; }
FN uint4 eight(const float *x) { return {two(x[0], x[1]), two(x[2], x[3]), two(x[4], x[5]), two(x[6], x[7])}; }
FN void eight(uint4 v, float *x) {
    const unsigned w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) x[2 * k] = of_half(w[k] & 0xffff), x[2 * k + 1] = of_half(w[k] >> 16);
}
