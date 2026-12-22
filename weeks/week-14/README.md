# Week 14 — Contrastive learning and joint-embedding predictive architectures (JEPA)

Week 14 covers two ways to learn an embedding from unlabeled data. The L14a lecture trains an encoder
on pairs of altered copies of the same example. It shows that an encoder collapses when it trains on
such pairs alone, and derives the InfoNCE loss, which prevents the collapse with negatives. The L14a
example learns an embedding of handwritten digits without labels, and then classifies shifted digits
with ten labeled images of each digit.

The L14b lab uses 30 minutes of sensor readings from each of 400 simulated batches of the
Chylla–Haase reactor. Students compare an embedding with five time averages as predictors of fouling.

The L14c lecture trains an encoder to predict its own next embedding. This design is a joint-embedding
predictive architecture (JEPA). The lecture prevents collapse without negatives, and uses the trained
predictor to forecast how a system responds to controls. The L14c example learns the state of a
simulated heated tank from twenty sensors, twelve of which are broken.

The L14d lab forecasts the last 160 minutes of a polymerization batch from the first 40 minutes and
the planned feed. The lab trains its own model. The reference weights are in `L14d/data/reactor-jepa.jld2`.

The L14a example reads 1,000 images of each handwritten digit from `data/mnist-digits-1000.jld2`. The
L14c example simulates its own data.

## Learning objectives

By the end of the week, students should be able to:

1. build positive pairs from unlabeled examples, and explain why an encoder that trains on positive pairs alone collapses;
2. write the InfoNCE loss as a softmax over similarities, and explain how its gradient pulls partners together and pushes negatives away;
3. explain why a JEPA can ignore noise that an autoencoder reproduces, and prevent the collapse of a JEPA with variance and covariance penalties; and
4. roll the embedding of a trained JEPA forward to forecast how a system responds to a sequence of controls.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L14a | Mon. Apr. 26 | Contrastive learning | [Lecture](L14a/CHEME-5820-L14a-Lecture-ContrastiveLearning-Spring-2027.ipynb) · [Digits without labels example](L14a/CHEME-5820-L14a-Example-DigitsWithoutLabels-Spring-2027.ipynb) |
| L14b | Tue. Apr. 27 | Contrastive Learning from Reactor Measurements | [Lab](L14b/CHEME-5820-L14b-Lab-ContrastiveReactor-Spring-2027.ipynb) · [Lab solution](L14b/CHEME-5820-L14b-Lab-ContrastiveReactorSolution-Spring-2027.ipynb) |
| L14c | Wed. Apr. 28 | Joint-embedding predictive architectures (JEPA) | [Lecture](L14c/CHEME-5820-L14c-Lecture-JointEmbeddingPrediction-Spring-2027.ipynb) · [Heated tank example](L14c/CHEME-5820-L14c-Example-HeatedTankJEPA-Spring-2027.ipynb) |
| L14d | Thu. Apr. 29 | Predicting a Batch from Its First Forty Minutes | [Lab](L14d/CHEME-5820-L14d-Lab-ReactorJEPA-Spring-2027.ipynb) · [Lab solution](L14d/CHEME-5820-L14d-Lab-ReactorJEPASolution-Spring-2027.ipynb) |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L14b | Learn an embedding from pairs of noisy windows and test how well it records fouling | The three discussion activities, your partner's name, and the check-in number |
| L14d | Train a predictive embedding and forecast the next eight intervals under a planned feed | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia Setup.jl
```

Then validate week 14 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-14/runtests.jl
```
