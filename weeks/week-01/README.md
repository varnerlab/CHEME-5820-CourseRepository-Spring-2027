# Week 1 — Course introduction and K-means clustering

Week 1 introduces the course and then teaches K-means clustering. The L1a lecture
describes what models learn from and where the course goes, and it ends with a live
demo: one line of linear algebra restores a damaged digit, draws digits out of
static, and turns up inside a small transformer that writes. The L1b lab checks that
the course environment runs on your laptop.

The L1c lecture develops Lloyd's K-means algorithm, and its example clusters a
customer spending dataset. The L1d lab applies K-means to a heart failure clinical
dataset.

The L1a demo reads 3,000 images of handwritten digits from
`L1a/data/mnist-digits-300.jld2`, and it loads the trained transformer from
`L1a/data/nanogpt-shakespeare.jld2`.

## Learning objectives

By the end of the week, students should be able to:

1. describe attention as a weighted average of stored examples, and tell supervised, unsupervised, and self-supervised learning apart;
2. run a course notebook from top to bottom and load the functions in a meeting's `src` folder;
3. describe how clustering groups unlabeled data points by similarity;
4. apply Lloyd's K-means algorithm, with its assignment and update steps;
5. choose the number of clusters with the silhouette score and the Calinski-Harabasz index;
6. rescale continuous features and recode binary features before clustering; and
7. compare the clusters of a clinical dataset with a clinical outcome that the clustering did not use.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L1a | Mon. Jan. 25 | Course introduction: what can a machine learn from data? | [Lecture](L1a/CHEME-5820-L1a-Lecture-CourseIntroduction-Spring-2027.ipynb) · [Live demo](L1a/CHEME-5820-L1a-Example-OneEquation-Spring-2027.ipynb) |
| L1b | Tue. Jan. 26 | Setup and system check | [Lab](L1b/CHEME-5820-L1b-Lab-SetupAndSystemCheck-Spring-2027.ipynb) |
| L1c | Wed. Jan. 27 | Unsupervised learning and K-means clustering | [Lecture](L1c/CHEME-5820-L1c-Lecture-KMeans-Spring-2027.ipynb) · [Example](L1c/CHEME-5820-L1c-Example-KMeansCustomerSpending-Spring-2027.ipynb) · [Silhouette score](L1c/CHEME-5820-L1c-Advanced-SilhouetteScore-Spring-2027.ipynb) · [Calinski-Harabasz index](L1c/CHEME-5820-L1c-Advanced-CHIScore-Spring-2027.ipynb) |
| L1d | Thu. Jan. 28 | K-means clustering of a heart failure clinical dataset | [Lab](L1d/CHEME-5820-L1d-Lab-KMeansHeartFailure-Spring-2027.ipynb) · [Lab solution](L1d/CHEME-5820-L1d-Lab-KMeansHeartFailureSolution-Spring-2027.ipynb) · [K-means algorithm](L1d/CHEME-5820-L1d-Algorithm-KMeans-Spring-2027.ipynb) |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L1b | Finish the week 0 system check, run the greeting and the data cloud, and run the L1b system check | Whether the L1b system check passed, and the check-in number |
| L1d | Cluster the 299 patients with K-means, check that the energy decreases, and compare the clusters with the `death_event` label | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 1 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-01/runtests.jl
```
