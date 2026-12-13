# Temperature-aware selective log-softmax: research follow-up

Base upstream: 0ddb8f9d162c18faf0ac8de3960bccd916e7c758. Issue #8964.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research/selective_score_probe.py
Local PyTorch 2.10.0+cpu, one thread. Isolated arithmetic, not installed TRL.

144 matched configurations, errors >1e-4 against FP64 centered reference:
| Method | Forward | Gradient | Max forward | Max gradient |
|---|---:|---:|---:|---:|
| Original |54|36|19.8712747733|5.6602069804|
| Shift after temperature |36|12|13.1297807031|0.9630392806|
| Recompute |0|0|5.88587865e-6|3.86552528e-7|
| Native center-first |0|0|5.88587865e-6|3.60602585e-7|

Gradcheck and gradgradcheck passed on a small double precision test with duplicate indices.
Shape (4,128,32768), 4 indices per position, temperature 1: additional saved
storage excluding input storage/aliases: original 2048 B, previous centered
67110912 B, recompute 0 B, native 67108864 B. Median of 3 post-warmup wall
clock measurements: 0.131734, 0.105000, 0.238841, 0.141793 s respectively.
Not peak RSS or GPU memory. Recompute is slower than baseline.
The simpler native implementation matches numerical accuracy.
Equal uniform policies, common offset 1e6 / 1e8, vocab 17, temperature 1:
original ratios 1.0209293 / 17; centered and recompute both 1.

Limitations: synthetic extreme logits, no real training prevalence evidence,
no installed TRL integration, no GPU or Triton tests. The probe does not implement
the complete public API (e.g. row mask or squeezed index) or promise nonfinite
gradient compatibility. Recompute is experimental, not a proposed production
change. Centering and recomputation are established numerical techniques.
The issue is unassigned; respect upstream AI and practical-use policy.
No new upstream PR, merge or authorship claimed. AI-assisted research.
