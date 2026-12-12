# RIAYN report (LaTeX)

LaTeX version of `docs/paper/riayn_writeup.md`, one file per main section.

```
main.tex                  preamble, title, \input of each section, bibliography
sections/00_abstract.tex
sections/01_introduction.tex
sections/02_related_work.tex
sections/03_method.tex
sections/04_setup.tex
sections/05_results.tex   tables 1-2, figures 1-3
sections/06_discussion.tex
sections/07_future_work.tex
sections/A_reproducibility.tex   (appendix)
references.bib            every entry checked against Crossref / arXiv / DBLP / the source repo (2026-12-12)
figures/                  copies of docs/paper/figures (regenerate: python scripts/make_writeup_figures.py)
```

Build (TeX Live or MiKTeX): `latexmk -pdf main.tex`, or `pdflatex main; bibtex main; pdflatex main; pdflatex main`.
On Overleaf: upload this folder as is.

Parts 1 (beam search) and 2 (Chávez) of the project can go in as `sections/part1_*.tex` and
`sections/part2_*.tex`, with their entries added to the same `references.bib`.
