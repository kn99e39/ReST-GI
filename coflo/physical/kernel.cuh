// What the kernels of the package share; every source (*.cu) includes it. coflo.physical.cuda_kernel compiles them at run time.
// ``real`` is the type of the arithmetic, given at compilation: float, or double for the comparisons of the tests.
#pragma once
#ifndef __CUDACC_RTC__                  // an editor reads this, as C++ (.clangd): the names that the compiler of the kernels has built in
#include <math.h>
#define real float
#define __device__
#define __global__
#define __forceinline__ inline
struct { unsigned x; } blockIdx, blockDim, threadIdx;
struct float4 { float x, y, z, w; };
template <class T> T atomicAdd(T *, T);
template <class T> T atomicMin(T *, T);
int __popc(unsigned), __ffs(int), __float_as_int(float);
#endif

#define FN __device__ __forceinline__
#ifdef RAYS                             // the source once more, for a kernel that traces rays (coflo.physical.ray_kernel)
#define KERNEL static __device__ __forceinline__ void
#define LANE(n) const unsigned lane = launch_index(); if (lane >= (n)) return
#else
#define KERNEL extern "C" __global__ void
#define LANE(n) const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x; if (lane >= (n)) return
#endif

__device__ constexpr real operator""_r(long double x) { return real(x); }          // 0.5_r: a constant of the arithmetic's type. (0.5
__device__ constexpr real operator""_r(unsigned long long x) { return real(x); }   // is double, and so is what is computed with it)
constexpr real PI = real(3.14159265358979323846);

template <class T> FN T least(T a, T b) { return b < a ? b : a; }
template <class T> FN T most(T a, T b) { return a < b ? b : a; }
template <class T> FN T between(T x, T low, T high) { return x < low ? low : high < x ? high : x; }

struct vec { real x, y, z; };
FN vec operator+(vec a, vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FN vec operator-(vec a, vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FN vec operator*(real s, vec a) { return {s * a.x, s * a.y, s * a.z}; }
FN real dot(vec a, vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FN vec cross(vec a, vec b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
FN real norm(vec a) { return sqrt(dot(a, a)); }

struct Between {                            // a place on an axis of n nodes: the node below and the way to the next one
    int k;
    float f;
    FN Between(float x, int n) : k(least(int(x), n - 2)), f(x - k) {}
    FN float weight(int upper) const { return upper ? f : 1 - f; }
};
FN void take(float *L, float w, const float *from) { for (int c = 0; c < 3; ++c) L[c] += w * from[c]; }
FN void give(float *to, float w, const float *L) { for (int c = 0; c < 3; ++c) atomicAdd(to + c, w * L[c]); }

struct Hit {                                // what a ray meets first (nearest): the point o + t d on a triangle
    real t;
    int instance, prim;                     // the mesh by its number in its group (-1: a mesh by itself), its triangle; prim < 0: the ray met nothing
    real u, v;                              // the weights of the triangle's second and third corner at the point
    bool back;                              // whether the ray came from the side from which the triangle's corners go round clockwise
};

enum { FROM_FRONT = 16, FROM_BEHIND = 32 };                 // for a ray that asks some triangles alone (nearest, ``only``): those that it meets from this side, the others are passed
#ifdef RAYS
//RAYS
#else
FN bool passes(unsigned long long, vec, vec, real, real, unsigned = 255) { return true; }
FN Hit nearest(unsigned long long, vec, vec, real, real to, unsigned = 255, unsigned = 0) { return {to, -1, -1, 0, 0, false}; }
FN void gather_by(unsigned, unsigned) {}   // lanes whose last ray (nearest) met alike things, and that give the same hint (its lowest bits), go on side by side
#endif
