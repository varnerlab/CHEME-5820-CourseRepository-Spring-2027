# Week 4 — Kernel methods

Week 4 replaces inner products with kernel functions. The first two class days of the week fall in
the February break. The L4c lecture develops kernel functions and kernel ridge regression as the dual
form of ridge regression, and its example ranks S&P 500 firms with the eigenvectors of a covariance
matrix and of a kernel Gram matrix. The L4d lab predicts the growth rate of a stock from market
features with kernel regression. The L4c example and the L4d lab use the market file
`data/sp500-daily-vwap-2014-2024.jld2`, which holds the daily volume-weighted average share price of
424 tickers from 2014 to 2024.

## Learning objectives

By the end of the week, students should be able to:

1. state the conditions for a valid kernel function, and check them with the eigenvalues of a kernel matrix;
2. derive the dual form of ridge regression, and replace its inner products with a kernel to get kernel ridge regression; and
3. fit kernel regression to market data, and compare its test error with a linear model.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L4a | Mon. Feb. 15 | No class (February break) | |
| L4b | Tue. Feb. 16 | No class (February break) | |
| L4c | Wed. Feb. 17 | Kernel functions and kernel regression | [Lecture](L4c/CHEME-5820-L4c-Lecture-KernelFunctions-Spring-2027.ipynb) · [Example](L4c/CHEME-5820-L4c-Example-FirmSimilarityScores-Spring-2027.ipynb) · [Derivation](L4c/CHEME-5820-L4c-Derivation-CovarianceRedux-Spring-2027.ipynb) · [Advanced](L4c/CHEME-5820-L4c-Advanced-MercerTheorem-Spring-2027.ipynb) |
| L4d | Thu. Feb. 18 | Kernel regression in finance | [Lab](L4d/CHEME-5820-L4d-Lab-KernelRegression-Spring-2027.ipynb) |

## Read first from CHEME 5800

The L4c lecture and its derivation build on these CHEME 5800 Fall 2026 meetings.

| Meeting | CHEME 5800 meeting | What it covers |
|---|---|---|
| L4c | [L8c](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-08/L8c) | Ridge regression and its analytical solution, which the L4c lecture rewrites in its dual form |
| L4c | [L7a](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-07/L7a) | The empirical covariance matrix, principal component analysis, and the singular value decomposition |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L4d | Build moving-average features of the `SPY` growth rate, predict the growth rate of `UPS` with kernel regression and with a linear model, and search the kernel length scale and the regularization parameter | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 4 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-04/runtests.jl
```
