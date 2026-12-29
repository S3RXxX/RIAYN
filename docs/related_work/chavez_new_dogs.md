# Edgar Chávez: "New dogs for old tricks" — working notes

Talk: https://github.com/zevahcle/new-dogs-for-old-tricks (the old link spelled it "trickses", which returns 404).
Report chapter: `docs/report/sections/chavez/chavez.tex`. Code: `scripts/chavez/`. PDFs are kept locally in
`docs/related_work/pdf/` (ignored by git).

| Work | Read | Old trick | What it gives us |
|---|---|---|---|
| GRAFT, Inf. Syst. 144, 102812 | full | spatial-approximation trees (Navarro 2002) | fixed substrate, determinism, patience; finished graph holds at most 0.63 of true 10-NN on the 200k Wikipedia set |
| Dense, arXiv:2610.09041 | full | half-space-proximal test (Chávez et al. 2005) | pool / ending / spine; clustering of the kNN graph sets the cost of a cover |
| MISI, arXiv:2608.27422 | full | NAPP (Tellez, Chávez, Navarro 2013) | vote over a random sample; cannot resolve overlaps below order 1/sqrt(k_b) |
| SOLO, arXiv:2610.02387 | full | MISI's lists, scanned instead of voted | recall = coverage |
| Random-access wall, arXiv:2609.30493 | full | — | adaptive evaluations 20–27x below a dense kernel at d≈100 |
| Calibrated early termination, SISAP 2026, pp. 18–33 | full | PAC-NN (Ciaccia, Patella 2000) | per-query confidence for k = 1, given a known recall |

## Answers to the brief's questions

1. **Per index:** chapter section "Four indexes and their old tricks".
2. **What applies to construction:** Dense's partition and all-pairs stages match RIAYN's forest and leaves. Its
   pruning does not apply: it removes true neighbours.
3. **SOLO against the stopping rule:** neither is a special case of the other. **Correction to the brief:** SOLO's
   certificate *does* need exact neighbours for a query sample; what it avoids is serving each setting. It is an
   expected value, not a bound. The guarantee for RIAYN comes from a betting test instead (proof in the chapter).
4. **MISI as a filter or leader assignment:** unlikely to help, by its own resolution limit. Not tested.

## Dense, cells and 2M (E4-E6)

- k-means cells cover far more true pairs than the forest at equal pairs. Inside RIAYN: 20.7 s against 22.9 s at 2M
  (two runs each, settings chosen on the same data).
- The centres need a two-level search at 2M; a flat one makes the hybrid slower than RIAYN.
- Dense alone: 93 s at 2M for recall 0.8. Its ending cuts recall@15 from 0.815 to 0.513 (200k).
- Betting rule at 2M: 300 points are not enough (35% of replays not stopped after 6 iterations); 1000 are.

## Still open

- The hybrid with more seeds, settings chosen on held-out data, and the full 6.35M set.
- The betting rule is replayed, not implemented in RIAYN.
