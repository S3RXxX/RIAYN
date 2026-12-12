# RIAYN method (native C++ pipeline)

Goal: an all-kNN graph (SISAP 2026 Task 1) built around **stochastic 1-bit quantization**,
compared with a PiPNN-style baseline under the same engineering (same C++ core, same
threading, same NN-descent sampling), so differences come from the method.

## Stochastic sketches
Sketch r of x: bit k = [x_k + tau * s * g > 0], g ~ N(0, 1), i.e. P(bit = 1) = Phi(x_k / (tau s)).
tau = 0 gives the sign sketch. 1024 dims = 16 words = 128 bytes (16x smaller than float16).
`cpp/src/sketch.hpp`.

## Pipeline (each stage switchable; `riayn.native`, `scripts/run_native_knn.py`)
| Stage | PiPNN-style baseline | RIAYN |
|---|---|---|
| Partition | random leaders, points go to `fanout` nearest leaders by **float GEMM**; overlap from fanout | same recursion in **Hamming space**; replica r uses **its own stochastic sketch**, so overlap comes from the quantization noise (pairs near a boundary fall together in some sketches and apart in others) |
| Leaf kNN | exact Gram matrix (GEMM) | **Hamming Gram** (XOR/popcount), exact dot only for the c_leaf closest per row |
| Refinement | NN-descent, local joins as GEMMs | NN-descent, **Hamming-gated** joins: exact dot only if a + b cos(pi h / D) + z sigma can beat the worst pool entry of either point; (a, b, sigma) refitted every iteration on pool pairs |

Both use regular, vectorised kernels: a 6x16 AVX2/FMA GEMM micro-kernel (float), and a
4-wide popcount block kernel (binary).

## Objective
Task 1 ranks by speed at recall@15 >= 0.8. Main config: `configs/experiments/target80_wikipedia.yaml`
(stops each setting at the first iteration reaching 0.8). Current best on Wikipedia dev (200k x 1024):
RIAYN 1.40 s vs tuned PiPNN-style 2.77 s (see research log, 2026-12-12).

## Questions the comparison answers
1. Can the 1-bit pipeline reach the baseline's recall in less time? (recall-vs-time curves)
2. Does quantization noise (tau > 0) beat deterministic sign sketches as a source of overlap?
3. Does it beat fanout (PiPNN's deterministic overlap) at equal cost?
4. Which 1-bit stage contributes what? (ablations)
