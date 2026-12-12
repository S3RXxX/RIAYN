# Ideas

## Stochastic 1-bit quantization
- Deterministic sign quantization loses all information about *how* positive or
  negative a coordinate is.
- Instead, set each bit with a probability depending on the value: coordinates
  far from 0 almost always keep their sign, coordinates near 0 are close to a
  coin flip.
- Repeat R times. Two points that are truly close should collide (or be close
  in Hamming distance) in most repetitions; spurious collisions should not
  repeat.
- Combine with candidate refinement ideas from other challenge participants and
  from E. Chávez's work.

## Roadmap
Priorities and backlog: `docs/notes/roadmap.md` (scaling/RAM first, then a clean stochastic-quantization study, then speed).

## 1-bit codes "as if they were 8-bit" (user, 2026-12-12)
Three readings of "join 8 dimensions of 1 bit into one byte and use vectorized byte arithmetic":
1. **Symmetric (1-bit vs 1-bit):** this is what Hamming on packed words already is
   (64 dims per word, XOR + POPCNT). The byte view gives a faster AVX2 kernel: XOR 32 bytes
   (= 256 dims) at once, popcount with the `vpshufb` nibble table (Mula / Harley-Seal), sums with
   `vpsadbw`. Gain: the constant factor of Hamming blocks only. Estimate quality unchanged.
2. **Asymmetric (int8 vs 1-bit), the promising one:** keep one side exact. For a point q (its int8
   rotated vector), dot(q, sign(y)) = sum_k q_k (2 b_k - 1). Group y's bits by 4 (a nibble): for each
   group g, precompute a 16-entry table T_g[pattern] = sum of +-q_k over its 4 dims; then the dot is a
   sum of table lookups indexed by y's nibbles. `vpshufb` does 32 lookups per instruction: the
   "fast scan" trick of FAISS PQ4 / RaBitQ. One table per q (d/4 x 16 bytes = 4 KB for d = 1024,
   in L1) serves all of q's candidates: a leaf row, or a point's NN-descent neighbourhood.
   The estimate is much better than symmetric Hamming (only one side quantized; RaBitQ gives
   an unbiased estimator with error ~ 1/sqrt(d)), so the gate/rerank needs fewer exact products.
   Tables need 8-bit entries: scale/round the partial sums (as RaBitQ/fast-scan do).
3. **Joining R stochastic sketches per dimension:** with *shared* thresholds, the sum over R
   sketches of bit k counts how many random thresholds lie below x_k: a randomized
   (dithered) scalar quantizer with R + 1 levels. R = 7 or 15 sketches ~ 3-4 bit codes,
   and Hamming over them = L1 between the quantized coordinates. This is where the stochastic
   idea becomes a multi-bit code built only from 1-bit operations: test it against
   deterministic 2-4 bit quantization at equal bytes (probe `stochastic_shared_wikipedia.yaml`, rank-shared rows).
