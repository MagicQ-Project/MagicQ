# docs/paper: companion material for the MagicQ article

This directory belongs to the article *MagicQ: a high-performance library for studying quantum magic in pure and mixed many-body states* ([arXiv:2612.20433v2](https://arxiv.org/abs/2612.20433)). The article keeps two short appendices. Appendix A covers the core algorithms and estimators, and Appendix B the numerical validation and benchmark settings behind its figures. The longer technical material is kept here.

| File | Contents |
|---|---|
| [`technical-details.md`](technical-details.md) | The technical notes that the article links to. |
| [`archived-appendices.tex`](archived-appendices.tex) | The LaTeX source of the article's previous three-part appendices, kept verbatim for reference. |

## `technical-details.md`

The notes contain the following:

- Implementation, interface and threading details.
- The conditions under which positivity is checked.
- The seeds, per-point statistics and platform conventions of the validation studies, with further runs.
- The archived benchmarks, including every cell in which another program was faster or more accurate.

A table at the top of the notes lists each place in the article that refers to them.

## `archived-appendices.tex`

This file is not a standalone document and does not compile on its own. It is the `guide.tex` input of the article and uses the following:

- The article's macros, such as `\MagicQ`, `\code` and `\mqversion`.
- The benchmark values `\perf...` defined in the article's `perfdata03.tex`.
- The labels of the article's main text.

## Versions

The article describes release 0.1.1. The timings of its Fig. 8 and Table 2 were measured with commit [`577a770`](https://github.com/MagicQ-Project/MagicQ/commit/577a770b39f9cd2845a39f413581572159d43464), whose library sources are those of release 0.1.1 apart from the version number. The archived benchmarks in the notes were made with release v0, so their timings need not hold for release 0.1.1. The notes give the commands that check out this commit.

## Data

As stated in Appendix B of the article, the data of Figs. 5–7(a) are in `applications/data` of the release. Two calculations are supplied with the article as separate archives instead:

- `MagicQ-Fig7b-convergence.zip` holds the initial-state-weighted calculation of Fig. 7(b).
- `MagicQ_performance_benchmarks.zip` holds the timing comparison of Fig. 8.

These archives are not part of this directory.
