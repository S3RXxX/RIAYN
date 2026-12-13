# RIAYN project report (LaTeX)

One document in three parts, plus shared front and closing sections. Each part lives in its own folder and
refers to the others by label (`part:riayn`, `part:beam`, `part:chavez`), so the part order in `main.tex` can
change freely.

```
main.tex                         preamble, title, table of contents, \part headings, \input of every section
sections/00_abstract.tex         whole project
sections/01_introduction.tex     Task 1, motivation, the three parts, contributions
sections/02_setup.tex            common setup: data, recall, hardware, the three kinds of time
sections/riayn/                  Part I   RIAYN (project part 3): related_work, method, setup (comparison
                                          protocol), results, discussion
sections/beam/beam_search.tex    Part II  beam search (project part 1)
sections/chavez/chavez.tex       Part III Chavez's indexes (project part 2): placeholder for now
sections/90_synthesis.tex        what the parts say together (has a TODO for Part III)
sections/91_future_work.tex
sections/A_reproducibility.tex   appendix, per part
references.bib                   one bibliography for all parts; every entry checked against Crossref / arXiv /
                                 the publisher or source repo
figures/                         fig*.png: copies of docs/paper/figures (python scripts/make_writeup_figures.py)
                                 part1_*.png: copies of results/beam/fig_*.png (scripts/beam/)
```

Build (TeX Live 2026 is installed at `C:\texlive\2026`): `latexmk -pdf main.tex`, or
`pdflatex main; bibtex main; pdflatex main; pdflatex main`. On Overleaf: upload this folder as is.

Project part numbers (1 beam search, 2 Chavez, 3 RIAYN) differ from the report's part order (I RIAYN, II beam
search, III Chavez); file and folder names use topics, not numbers, to avoid confusion.
