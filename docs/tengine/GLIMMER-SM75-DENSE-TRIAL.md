# Experimental Glimmer dense prefill specialization on SM75

This branch is an experimental Windows-native single-card prototype, based on T-Engine 53e6309. It adds TileLang-generated packed W4A8 kernels for QKVG, fused gate/up, down, and attention output, specialized for the 2,048-row prefill chunk on RTX 2080 Ti. The original numerical format and BF16 outputs are preserved; unsupported calls fall back to stock.

Build experiment: native Windows Visual Studio 2022, CUDA 13.0, NVIDIA driver 610.88, CMake/Ninja, SM75 architecture, QE_SM75_PORT. Generated kernels require TileLang 0.1.16 headers and corresponding CUTLASS include directories via TILELANG_ROOT. This is a draft research branch; the CMake build dependency and Linux/default-build guard need refinement before an upstream PR. The runtime flags are disabled unless explicitly enabled: G1_TL_QKVG=1, G1_TL_MLP=1, G1_TL_O=1.

Paired synthetic kernel results, versus original CUDA, at 2,048 input rows:
- Gate/up: 17.025 to 11.455 ms (32.7% lower latency).
- Down: 8.206 to 5.228 ms (36.3% lower latency).
- Attention output: 1.956 to 1.271 ms (35.0% lower latency).
- Gate/up and down matched 54,525,952 BF16 elements and 2,048 row maxima.

Single-user end-to-end, official Muse Glimmer 1.5 30B INT4 plus matching assistant; 8,192 cold input tokens, 95 output tokens, synthetic retrieval, seed 3421, low reasoning effort. On instrumented Windows native qglimmer:
- Installed stock earlier: 6.453 s prefill, 7.426 s total, 107.73 tok/s.
- Same-build QKVG only: 6.248 s prefill.
- QKVG + both MLP projections: 5.130 s prefill (17.9% less time than same-build control).
- Adding O: 5.067 s prefill (0.35% reduction versus that run's 5.084 s control; isolated O stage was 401.04 to 269.24 ms).
Exact input IDs, complete assistant output, retrieval correctness and 77/359 DFlash drafts accepted matched across these runs. Separate run comparisons are indicative; no general workload or multi-user claim, and upstream contribution tests remain pending.

No CUDA binary, model weights, private prompts or local runtime config are included. Checked-in generated sources reflect the tested Windows adaptations.
