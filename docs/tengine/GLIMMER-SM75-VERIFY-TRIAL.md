# Glimmer SM75 DFlash verification

Stacked on the experimental dense-prefill branch for shared instrumentation; no new kernel or model dependencies. Existing register-based verification kernel k_verify_t is selected for the measured 16, 24 and 32 row target graphs. Guarded on single-card SM75, matching full layer/buffer conditions. G1_REG_VERIFY=1 opts in; other shapes, including the 24/32-row O projection, retain the stock path.

Measured single-user 8K cold retrieval, official Muse Glimmer 1.5 30B INT4 with matching assistant on RTX 2080 Ti 22 GiB, Windows native CUDA 13.0 and driver 610.88. Same DLL, 95 generated tokens, seed 3421, low effort, two slots, no prefix cache. Identical input IDs, full response, correct retrieval and 77/359 accepted DFlash proposals.

| Metric | Dense prefill only | Dense + register verification |
|---|---:|---:|
| Prefill (s) | 5.085 | 5.110 |
| Decode (tok/s) | 107.21 | 142.39 |
| Verification graph time (ms) | 791.1 | 570.7 |
| Total request (s) | 6.051 | 5.864 |

32.8% faster decode on this fixture. There were 17 identical verification rounds (7 x 16, 7 x 24, 3 x 32). Runtime replays counted 884 optimized launches each for QKVG, gate/up, and down; 364 O relaunches; warmup excluded. This is one matched single-user pair, not a production acceptance suite. Two additional prefill locality/prefetch ideas failed to improve medians and were not included.
