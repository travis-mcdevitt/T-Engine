// Generated together for the pinned Glimmer MLP. No dynamic allocations or stream changes.
// TileLang debug.h emits external device debug helpers in each CUDA translation unit.
// Give the MLP copy distinct identifiers on Windows. No kernel calls these helpers.
#define debug_print_buffer_value g1_mlp_debug_print_buffer_value
#define debug_print_msg g1_mlp_debug_print_msg
#include "mlp_glu.cu"
#include "mlp_down.cu"
#undef debug_print_msg
#undef debug_print_buffer_value

extern "C" cudaError_t g1_tl_mlp(cudaStream_t s, bool gate, const void* w, const void* sc,
        const float* grid, const void* q, const float* xs, const float* amax, void* out, float* maxout) {
    static_assert(sizeof(half_t)==2 && sizeof(uint)==4 && sizeof(ushort)==2);
    const auto* scales = static_cast<const half_t*>(sc);
    const auto* weights = static_cast<const uint*>(w);
    const auto* x = static_cast<const uint*>(q);
    auto* y = static_cast<ushort*>(out);
    if (gate)
        mlp_glu_kernel<<<dim3(624,32),128,6144,s>>>(amax, grid, scales, weights, x, xs, y, reinterpret_cast<int*>(maxout));
    else
        mlp_down_kernel<<<dim3(104,32),128,6144,s>>>(amax, grid, scales, weights, x, xs, y);
    return cudaPeekAtLastError();
}
