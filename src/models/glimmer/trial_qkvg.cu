// TileLang 0.1.16 SM75, packed QKVG, full 2048-token prompt chunks only.
// Keep the rounding helpers in a TU compiled without -use_fast_math.
#include "packed.cu"

extern "C" cudaError_t g1_tl_qkvg(cudaStream_t stream, const void* w, const void* sc,
                                    const float* grid, const void* q, const float* xs,
                                    const float* amax, void* out) {
    static_assert(sizeof(half_t) == 2 && sizeof(uint) == 4 && sizeof(ushort) == 2);
    packed_kernel<<<dim3(136, 32),128,6144,stream>>>(amax, grid, static_cast<const half_t*>(sc),
        static_cast<const uint*>(w), static_cast<const uint*>(q), xs, static_cast<ushort*>(out));
    return cudaPeekAtLastError();
}
