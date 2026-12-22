# Week 2 — Spectral clustering and linear discriminant analysis

Week 2 clusters data whose clusters K-means cannot separate, and then uses labels to reduce the
dimension of data. The L2a lecture develops spectral clustering with the graph Laplacian, and its
example clusters a customer spending dataset. The L2b lab separates two rings and two half-moons
with spectral clustering. The L2c lecture derives linear discriminant analysis (LDA), and its
example tells genuine banknotes from forged ones. The L2d lab applies LDA to a heart failure
clinical dataset.

## Learning objectives

By the end of the week, students should be able to:

1. build a similarity graph from data with a Gaussian similarity or a k-nearest-neighbor rule;
2. relate the zero eigenvalues of the graph Laplacian to the connected components of the graph;
3. cluster data with spectral clustering, and choose the number of clusters from the gaps between the eigenvalues;
4. derive the generalized eigenvalue problem of LDA from Fisher's criterion;
5. compute the LDA direction with SVD-based whitening, and classify data by projecting it onto that direction; and
6. explain how the directions that LDA keeps differ from the directions of largest variance that principal component analysis keeps.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L2a | Mon. Feb. 1 | Spectral clustering with the graph Laplacian | [Lecture](L2a/CHEME-5820-L2a-Lecture-SpectralClustering-Spring-2027.ipynb) · [Example](L2a/CHEME-5820-L2a-Example-SpectralClusteringCustomers-Spring-2027.ipynb) |
| L2b | Tue. Feb. 2 | Spectral clustering of rings and half-moons | [Lab](L2b/CHEME-5820-L2b-Lab-SpectralClustering-Spring-2027.ipynb) |
| L2c | Wed. Feb. 3 | Linear discriminant analysis | [Lecture](L2c/CHEME-5820-L2c-Lecture-LinearDiscriminantAnalysis-Spring-2027.ipynb) · [Example](L2c/CHEME-5820-L2c-Example-BanknoteLDA-Spring-2027.ipynb) |
| L2d | Thu. Feb. 4 | Linear discriminant analysis of a heart failure clinical dataset | [Lab](L2d/CHEME-5820-L2d-Lab-LDAHeartFailure-Spring-2027.ipynb) · [Lab solution](L2d/CHEME-5820-L2d-Lab-LDAHeartFailureSolution-Spring-2027.ipynb) |

## Read first from CHEME 5800

The L2a and L2c lectures build on these CHEME 5800 Fall 2026 meetings.

| Meeting | CHEME 5800 meeting | What it covers |
|---|---|---|
| L2a | [L4a](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-04/L4a) | Graphs, and the adjacency matrices that store their edges |
| L2a | [L11a](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-11/L11a) | Markov chains, their transition matrices, and stationary distributions computed by power iteration |
| L2a | [L14a](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-14/L14a) | Eigenvalues and eigenvectors, and how to compute them by power iteration and QR iteration |
| L2c | [L7a](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-07/L7a) | The singular value decomposition, and principal component analysis |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L2b | Cluster two rings and two half-moons with K-means, write the four spectral clustering functions in `L2b/src/Compute.jl`, and vary the width of the Gaussian similarity and the neighbor count | The three discussion activities, your partner's name, and the check-in number |
| L2d | Compute the scatter matrices and the LDA direction of the 299 patients, project the patients onto the LDA direction, and classify them with the midpoint rule | The three discussion activities, your partner's name, and the check-in number |

The weekly bundle includes the reference solution `L2b/src/Compute-solution.jl` beside the
student file `L2b/src/Compute.jl`. The L2b notebook loads the student file.

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia Setup.jl
```

Then validate week 2 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-02/runtests.jl
```
