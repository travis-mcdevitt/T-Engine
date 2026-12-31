#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/instruction/mma.h>
#include <tl_templates/cuda/atomic.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

#include "glu_epilogue.cuh"

extern "C" __global__ void mlp_glu_kernel(const float* __restrict__ Amax, const float* __restrict__ Grid, const half_t* __restrict__ Scale, const uint* __restrict__ W, const uint* __restrict__ X, const float* __restrict__ XS, ushort* __restrict__ Y, int* __restrict__ Z);
extern "C" __global__ void __launch_bounds__(128, 1) mlp_glu_kernel(const float* __restrict__ Amax, const float* __restrict__ Grid, const half_t* __restrict__ Scale, const uint* __restrict__ W, const uint* __restrict__ X, const float* __restrict__ XS, ushort* __restrict__ Y, int* __restrict__ Z) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* xs = ((void*)((char*)buf_dyn_shmem + 0));
  void* ws = ((void*)((char*)buf_dyn_shmem + 4096));
  int f[32];
  int p[32];
  uint qa[4];
  uint qb[4];
  int mx[1];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int broadcast_var = 0;
    *(int4*)(f + (i * 4)) = make_int4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  for (int g = 0; g < 26; ++g) {
    #pragma unroll
    for (int i_1 = 0; i_1 < 8; ++i_1) {
      int broadcast_var_1 = 0;
      *(int4*)(p + (i_1 * 4)) = make_int4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
    }
    for (int s = 0; s < 4; ++s) {
      #pragma unroll
      for (int i_2 = 0; i_2 < 2; ++i_2) {
        *(uint4*)(((uint*)xs) + ((i_2 * 512) + (((int)threadIdx.x) * 4))) = *(uint4*)(X + ((((((((int)blockIdx.y) * 106496) + (i_2 * 53248)) + ((((int)threadIdx.x) >> 2) * 1664)) + (g * 64)) + (s * 16)) + ((((int)threadIdx.x) & 3) * 4)));
      }
      *(uint4*)(((uint*)ws) + (((int)threadIdx.x) * 4)) = *(uint4*)(W + (((((((int)blockIdx.x) * 53248) + ((((int)threadIdx.x) >> 5) * 13312)) + (g * 512)) + (s * 128)) + ((((int)threadIdx.x) & 31) * 4)));
      __syncthreads();
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          qa[t] = ((uint*)xs)[((((((((int)threadIdx.x) & 63) >> 5) * 512) + (t * 128)) + ((((int)threadIdx.x) & 31) * 4)) + u)];
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
          uint z = ((uint*)ws)[(((((((int)threadIdx.x) >> 6) * 256) + (r * 128)) + ((((int)threadIdx.x) & 31) * 4)) + u)];
          qb[(r * 2)] = (z & (uint)252645135);
          qb[((r * 2) + 1)] = (z & (uint)4042322160);
        }
        #pragma unroll
        for (int i_3 = 0; i_3 < 4; ++i_3) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            tl::mma_sync<tl::DataType::kInt8, tl::DataType::kInt8, tl::DataType::kInt32, 8, 8, 16, false, true>(reinterpret_cast<unsigned*>(p + ((i_3 * 8) + (j * 2))), reinterpret_cast<const unsigned*>(qa + i_3), reinterpret_cast<const unsigned*>(qb + j));
          }
        }
      }
      __syncthreads();
    }
    #pragma unroll
    for (int j_1 = 0; j_1 < 4; ++j_1) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        float a = ((float)Scale[(((((((((int)blockIdx.x) * 3328) + ((((int)threadIdx.x) >> 6) * 1664)) + ((j_1 >> 1) * 832)) + (g * 32)) + ((((int)threadIdx.x) & 3) * 8)) + (e * 4)) + ((j_1 & 1) * 2))]);
        float o = ((float)Scale[((((((((((int)blockIdx.x) * 3328) + ((((int)threadIdx.x) >> 6) * 1664)) + ((j_1 >> 1) * 832)) + (g * 32)) + ((((int)threadIdx.x) & 3) * 8)) + (e * 4)) + ((j_1 & 1) * 2)) + 1)]);
        #pragma unroll
        for (int i_4 = 0; i_4 < 4; ++i_4) {
          f[(((i_4 * 8) + (j_1 * 2)) + e)] = (f[(((i_4 * 8) + (j_1 * 2)) + e)] + group_term(p[(((i_4 * 8) + (j_1 * 2)) + e)], XS[(((((g * 2048) + (((int)blockIdx.y) * 64)) + (((((int)threadIdx.x) & 63) >> 5) * 32)) + (i_4 * 8)) + ((((int)threadIdx.x) & 31) >> 2))], a, o, ((((j_1 & 1) * 8) + ((((int)threadIdx.x) & 3) * 2)) + e)));
        }
      }
    }
  }
  #pragma unroll
  for (int i_5 = 0; i_5 < 4; ++i_5) {
    mx[0] = 0;
    #pragma unroll
    for (int j_2 = 0; j_2 < 2; ++j_2) {
      #pragma unroll
      for (int e_1 = 0; e_1 < 2; ++e_1) {
        ushort v = to_glu(f[(((i_5 * 8) + (j_2 * 4)) + e_1)], f[((((i_5 * 8) + (j_2 * 4)) + e_1) + 2)], Grid[(((((((int)blockIdx.x) * 64) + ((((int)threadIdx.x) >> 6) * 32)) + (j_2 * 16)) + ((((int)threadIdx.x) & 3) * 2)) + e_1)], Grid[((((((((int)blockIdx.x) * 64) + ((((int)threadIdx.x) >> 6) * 32)) + (j_2 * 16)) + ((((int)threadIdx.x) & 3) * 2)) + e_1) + 8)], Amax[((((((int)blockIdx.y) * 64) + (((((int)threadIdx.x) & 63) >> 5) * 32)) + (i_5 * 8)) + ((((int)threadIdx.x) & 31) >> 2))]);
        Y[(((((((((((int)blockIdx.y) * 1277952) + (((((int)threadIdx.x) & 63) >> 5) * 638976)) + (i_5 * 159744)) + (((((int)threadIdx.x) & 31) >> 2) * 19968)) + (((int)blockIdx.x) * 32)) + ((((int)threadIdx.x) >> 6) * 16)) + (j_2 * 8)) + ((((int)threadIdx.x) & 3) * 2)) + e_1)] = v;
        mx[0] = max(mx[0], ((((int)v) & 32767) << 16));
      }
    }
    mx[0] = max(mx[0], __shfl_xor_sync((uint)4294967295, mx[0], 1, 32));
    mx[0] = max(mx[0], __shfl_xor_sync((uint)4294967295, mx[0], 2, 32));
    if ((((int)threadIdx.x) % 4) == 0) {
      AtomicMax((&(Z[((((((int)blockIdx.y) * 64) + (((((int)threadIdx.x) & 63) >> 5) * 32)) + (i_5 * 8)) + ((((int)threadIdx.x) & 31) >> 2))])), mx[0], 0);
    }
  }
}
