#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
__device__ __forceinline__ int8_t decode_byte(uint8_t b,int r) {
    return static_cast<int8_t>(r<8 ? (b & 15) : (b & 240));
}
__device__ __forceinline__ int group_term(int dot,float xsum,float s,float o,int r) {
    if (r>=8) {s *= 0.0625f; o = o*16.f+128.f;}
    // Casting the exact bounded integer dot gives the same float as the upstream MAGIC_BITS bias trick.
    float z=__fmaf_rn(xsum,o,__int2float_rn(dot));
    return __float_as_int(__fmaf_rn(z,s,12582912.f))-0x4b400000;
}
__device__ __forceinline__ uint16_t to_bf(int sum,float grid,float amax) {
    float sx=__half2float(__float2half_rn(fmaxf(__fdiv_rn(amax,127.f),0x1p-24f)));
    return __bfloat16_as_ushort(__float2bfloat16_rn(__int2float_rn(sum)*(grid*sx)));
}
