#pragma once
#include "numerics.cuh"
// As in gl::silu and E_GLU in prefill_products.cuh. Compile with engine.cu's -use_fast_math.
static __device__ __forceinline__ uint16_t to_glu(int gate,int up,float grid_g,float grid_u,float amax) {
    float sx = __half2float(__float2half_rn(fmaxf(__fdiv_rn(amax,127.f),0x1p-24f)));
    float p = __int2float_rn(gate) * (grid_g*sx), q = __int2float_rn(up) * (grid_u*sx);
    float h = p / (1.f + __expf(-p));
    return __bfloat16_as_ushort(__float2bfloat16_rn(h*q));
}
