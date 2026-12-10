# Week 8 — Feedforward networks and score-based diffusion

Week 8 builds feedforward neural networks and then uses a neural network to learn the score of a
data distribution. The L8a lecture introduces feedforward networks as compositions of layer
functions trained by backpropagation, and its example trains a network to classify handwritten
digits. The L8b lab trains a feedforward network to classify consumer credit scores, and compares
two saved networks of different widths. The L8c lecture defines the score of a density, learns the
score from noisy data by denoising score matching, and draws samples with annealed Langevin
dynamics, the basis of diffusion models. The L8d lab trains a score network on 96 stored digit
images and compares its samples with the samples of stochastic attention from the L7d lab.

The L8a example and the L8d lab read the MNIST digit file `data/mnist-digits-3000.jld2`, which holds
3,000 images of each digit, each 28 × 28 pixels. The L8a example loads the trained network in
`L8a/model-state-T3000-P500-E250-N512.jld2`. The L8b lab reads the credit file
`L8b/data/credit_score_dataset.csv`, which holds 99,960 customer records, and loads the two trained
networks in `L8b/data`.

## Learning objectives

By the end of the week, students should be able to:

1. explain how a feedforward network computes its output as a composition of layer functions, and how backpropagation computes the gradient of a loss with respect to the network parameters;
2. train and evaluate a feedforward classifier on tabular records, and read its confusion matrix;
3. explain the score of a density, denoising score matching, and annealed Langevin dynamics, and how these ideas lead to diffusion models; and
4. train a score network on stored digit images, sample it with annealed Langevin dynamics, and compare its samples with the samples of stochastic attention.

## Class-meeting sequence

| Meeting | Day | Topic | Notebooks |
|---|---|---|---|
| L8a | Mon. | Feedforward neural networks | [Lecture](L8a/CHEME-5820-L8a-Lecture-FeedforwardNetworks-Spring-2027.ipynb) · [Example](L8a/CHEME-5820-L8a-Example-FeedforwardDigits-Spring-2027.ipynb) · [Backpropagation](L8a/CHEME-5820-L8a-Advanced-Backpropagation-Spring-2027.ipynb) · [Activation functions](L8a/CHEME-5820-L8a-Advanced-ActivationFunctions-Spring-2027.ipynb) · [McCulloch–Pitts neurons](L8a/CHEME-5820-L8a-Advanced-McCullochPittsNeurons-Spring-2027.ipynb) |
| L8b | Tue. | Classification of consumer credit scores | [Lab](L8b/CHEME-5820-L8b-Lab-CreditRiskNetwork-Spring-2027.ipynb) |
| L8c | Wed. | Score-based diffusion models | [Lecture](L8c/CHEME-5820-L8c-Lecture-ScoreBasedDiffusion-Spring-2027.ipynb) · [Example](L8c/CHEME-5820-L8c-Example-DiffusionGaussianMixture-Spring-2027.ipynb) |
| L8d | Thu. | Diffusion versus stochastic attention | [Lab](L8d/CHEME-5820-L8d-Lab-DiffusionVersusStochasticAttention-Spring-2027.ipynb) |

The dates will be added when the Cornell Registrar posts the Spring 2027 calendar.

## Read first from CHEME 5800

The L8a lecture builds on these CHEME 5800 Fall 2026 meetings.

| Meeting | CHEME 5800 meeting | What it covers |
|---|---|---|
| L8a | [L9a](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-09/L9a) | Linear classification and the perceptron, a single layer that the L8a lecture stacks into a feedforward network |
| L8a | [L12c](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-12/L12c) | Deep Q-learning, which trains a network by gradient descent to compute action values from the state |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L8b | Encode the credit records, train or load a feedforward classifier, compute its training and test accuracy and its confusion matrix, and compare two saved networks of different widths | The three discussion activities, your partner's name, and the check-in number |
| L8d | Write the denoising score matching loss, the annealed Langevin sampler, and the nearest-memory similarity, train a score network on 96 stored digit images, and compare its samples with the samples of stochastic attention | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 8 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-08/runtests.jl
```
