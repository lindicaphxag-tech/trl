# Pivot-excluded Log1p with a zero-sum VJP (research only)

2026-12-13, PyTorch 2.10.0+cpu. AI-generated experiment; human review and upstream acceptance outstanding. Not a production patch. Finite logits only.

For the selected maximum token j, write t=sum_{i!=j} exp(x_i-x_j), so log p_j=-log1p(t). A direct AD implementation can nevertheless lose the small pivot gradient by cancellation. The custom reverse-mode prototype computes nonpivot components of g = scatter_add(c) - sum(c)*softmax(x) and recovers g_j=-sum_{i!=j}g_i using shift invariance. This handles repeated selected indices. The method is a numerical implementation of established identities, not a novelty claim.

Run python test_pivot_vjp.py. In 27 dominant-token stress configurations with vocabulary 2/17/257 and logit gaps 10..80: original and centered each give 7/27 nonzero forward values and 7/27 nonzero pivot gradients; pivot-log1p plus ordinary AD gives 27/27 nonzero forward values but 7/27 nonzero gradients; custom VJP gives 27/27 for both. Largest relative errors in this grid 1.8993e-7 (forward), 1.3057e-7 (pivot gradient). Ordinary random/tied/uniform values and weighted VJP comparisons: 48 cases, max absolute forward/gradient errors 8.1189e-7 / 1.2757e-6; gradcheck 6/6 and gradgradcheck 6/6.

Limitations: analytic reference for the structured tail; float64 log_softmax reference for normal inputs; no GPU, production memory/latency, nonfinite, compile, vmap/JVP or training validation. Recovering one coordinate by summing all others can itself accumulate error under cancellation. Do not generalize these observations to all logits or claim paper-level novelty. The smaller centered candidate is separate (issue https://github.com/huggingface/trl/issues/8964).
