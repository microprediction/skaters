# When Is Relative Error Appropriate?

**MAPE, Measurement Scales, and Generalized Distances**

A LaTeX technical note about why and when MAPE and related losses express a
sensible forecasting objective. It combines metric-space relative losses,
scale invariance, measurement coordinates, local scale geometry, and the point
forecasts elicited by different losses.

- [Read the PDF](relative-loss.pdf).
- [LaTeX source](relative-loss.tex).
- [Bibliography](references.bib).

The note includes proofs of the ratio-loss representation, its weighted-power
specialization, the limitation of arbitrary monotone invariance, and the
logarithmic form of an invariant length metric. A lognormal example shows how
the same positive predictive distribution yields different optimal actions
under different relative losses. It also explains how this question differs
from the consistency analysis in de Myttenaere et al.,
[arXiv:1605.02541](https://arxiv.org/abs/1605.02541).

A brief discussion of probabilistic prediction distinguishes exact distribution
transport and invariant log-score differences from the practical effects of
restricted model families, scoring geometry, and downstream point decisions.

The contribution is a synthesis of established ideas and elementary
consequences, with explicit assumptions and primary references. It changes no
forecasting or scoring implementation.

## Build

From this directory, with [Tectonic](https://tectonic-typesetting.github.io/)
installed:

```bash
./compile.sh
```

Tectonic runs the required LaTeX and BibTeX passes and writes `relative-loss.pdf`.
It may download TeX packages on the first build. The PDF is committed so the
note can be reviewed without a local TeX installation.

With a conventional TeX installation, the equivalent commands are:

```bash
pdflatex relative-loss.tex
bibtex relative-loss
pdflatex relative-loss.tex
pdflatex relative-loss.tex
```
