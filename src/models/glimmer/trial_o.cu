#define debug_print_buffer_value g1_o_debug_print_buffer_value
#define debug_print_msg g1_o_debug_print_msg
#include "dense_o.cu"
#undef debug_print_msg
#undef debug_print_buffer_value
extern "C" cudaError_t g1_tl_o(cudaStream_t s, const void* w, const void* sc, const float* grid,
                               const void* q, const float* xs, const float* amax, void* out) {
    static_assert(sizeof(half_t)==2 && sizeof(uint)==4 && sizeof(ushort)==2);
    dense_o_kernel<<<dim3(104,32),128,6144,s>>>(amax,grid,static_cast<const half_t*>(sc),
        static_cast<const uint*>(w),static_cast<const uint*>(q),xs,static_cast<ushort*>(out));
    return cudaPeekAtLastError();
}
