# Week 4 — Kernel methods and K-nearest neighbors

Week 4 replaces inner products with kernel functions, and then classifies data by the labels of
similar examples. The L4a lecture develops kernel functions and kernel ridge regression as the dual
form of ridge regression, and its example ranks S&P 500 firms with the eigenvectors of a covariance
matrix and of a kernel Gram matrix. The L4b lab predicts the growth rate of a stock from market
features with kernel regression. The L4c lecture develops K-nearest neighbors (KNN) classification
with distances and with kernel similarities. The L4d lab classifies chemicals as readily
biodegradable or not with a weighted kernelized KNN model. The L4a example and the L4b lab use the
market file `data/sp500-daily-vwap-2014-2024.jld2`, which holds the daily volume-weighted average
share price of 424 tickers from 2014 to 2024.

## Learning objectives

By the end of the week, students should be able to:

1. state the conditions for a valid kernel function, and check them with the eigenvalues of a kernel matrix;
2. derive the dual form of ridge regression, and replace its inner products with a kernel to get kernel ridge regression;
3. fit kernel regression to market data, and compare its test error with a linear model;
4. classify data with K-nearest neighbors, using a distance or a kernel similarity; and
5. choose the number of neighbors and the kernel parameter of a KNN model from the test accuracy, precision, and recall.

## Class-meeting sequence

| Meeting | Day | Topic | Notebooks |
|---|---|---|---|
| L4a | Mon. | Kernel functions and kernel regression | [Lecture](L4a/CHEME-5820-L4a-Lecture-KernelFunctions-Spring-2027.ipynb) · [Example](L4a/CHEME-5820-L4a-Example-FirmSimilarityScores-Spring-2027.ipynb) · [Derivation](L4a/CHEME-5820-L4a-Derivation-CovarianceRedux-Spring-2027.ipynb) · [Advanced](L4a/CHEME-5820-L4a-Advanced-MercerTheorem-Spring-2027.ipynb) |
| L4b | Tue. | Kernel regression in finance | [Lab](L4b/CHEME-5820-L4b-Lab-KernelRegression-Spring-2027.ipynb) |
| L4c | Wed. | K-nearest neighbors classification | [Lecture](L4c/CHEME-5820-L4c-Lecture-KNNClassification-Spring-2027.ipynb) · [Example](L4c/CHEME-5820-L4c-Example-KernelizedKNN-Spring-2027.ipynb) · [Advanced](L4c/CHEME-5820-L4c-Advanced-ConcentrationOfDistances-Spring-2027.ipynb) |
| L4d | Thu. | K-nearest neighbors classification of chemicals | [Lab](L4d/CHEME-5820-L4d-Lab-KNNBiodegradation-Spring-2027.ipynb) |

The dates will be added when the Cornell Registrar posts the Spring 2027 calendar.

## Read first from CHEME 5800

The L4a lecture and its derivation build on these CHEME 5800 Fall 2026 meetings.

| Meeting | CHEME 5800 meeting | What it covers |
|---|---|---|
| L4a | [L8c](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-08/L8c) | Ridge regression and its analytical solution, which the L4a lecture rewrites in its dual form |
| L4a | [L7a](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-07/L7a) | The empirical covariance matrix, principal component analysis, and the singular value decomposition |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L4b | Build moving-average features of the `SPY` growth rate, predict the growth rate of `UPS` with kernel regression and with a linear model, and search the kernel length scale and the regularization parameter | The three discussion activities, your partner's name, and the check-in number |
| L4d | Split the QSAR chemicals into training and test sets, classify the test chemicals with a weighted kernelized KNN model, and sweep the number of neighbors and the kernel parameter | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 4 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-04/runtests.jl
```
