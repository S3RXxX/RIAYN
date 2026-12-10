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
