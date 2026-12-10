# Week 7 — Restricted Boltzmann machines, Langevin dynamics, and stochastic attention

Week 7 trains Boltzmann machines and then uses Langevin dynamics to generate data from an energy.
The L7a lecture introduces restricted Boltzmann machines and the contrastive divergence algorithm
that trains them, and its example trains a three-node Boltzmann machine by exact gradient ascent.
The L7b lab samples a restricted Boltzmann machine that was trained on handwritten digits, and
counts the wrong pixels in its reconstructions of corrupted digits. The L7c lecture adds Gaussian
noise to the modern Hopfield update, which turns memory retrieval into Langevin sampling, and shows
that the logits of a softmax classifier define an energy that the same sampler can use. The L7d lab
uses stochastic attention to retrieve and generate handwritten digits at several inverse
temperatures. The L7b notebooks read the USPS digit file `data/usps-digits.jld2`, which holds 7,291
images of 16 × 16 pixels, and the L7b lab loads the trained machine in
`L7b/data/trained_rbm_model.jld2`. The L7c examples and the L7d lab read the MNIST digit file
`data/mnist-digits-1000.jld2`, which holds 1,000 images of each digit, each 28 × 28 pixels.

## Learning objectives

By the end of the week, students should be able to:

1. explain how the two-layer structure of a restricted Boltzmann machine allows block Gibbs sampling, and how contrastive divergence approximates the gradient of the log-likelihood;
2. sample a trained restricted Boltzmann machine, and measure how many pixels its reconstructions of corrupted digits get wrong;
3. explain how adding Gaussian noise to the modern Hopfield update gives a Langevin sampler, and how the inverse temperature β moves the sampler between retrieval and generation; and
4. use stochastic attention to retrieve and generate handwritten digits, and use Langevin dynamics to draw digits from the class energy of a softmax classifier.

## Class-meeting sequence

| Meeting | Day | Topic | Notebooks |
|---|---|---|---|
| L7a | Mon. | Restricted Boltzmann machines | [Lecture](L7a/CHEME-5820-L7a-Lecture-RestrictedBoltzmannMachines-Spring-2027.ipynb) · [Example](L7a/CHEME-5820-L7a-Example-TrainingSmallBoltzmannMachine-Spring-2027.ipynb) · [Training algorithm](L7a/CHEME-5820-L7a-Advanced-TrainingBoltzmannMachines-Spring-2027.ipynb) |
| L7b | Tue. | Sampling and training a restricted Boltzmann machine | [Lab](L7b/CHEME-5820-L7b-Lab-RBMContrastiveDivergence-Spring-2027.ipynb) · [Block Gibbs sampling and contrastive divergence](L7b/CHEME-5820-L7b-Advanced-SamplingTrainingRBM-Spring-2027.ipynb) |
| L7c | Wed. | Energy methods: Langevin dynamics, stochastic attention, and classifier energies | [Lecture](L7c/CHEME-5820-L7c-Lecture-EnergyMethods-Spring-2027.ipynb) · [Stochastic attention example](L7c/CHEME-5820-L7c-Example-StochasticAttentionDigits-Spring-2027.ipynb) · [Classifier energy example](L7c/CHEME-5820-L7c-Example-JointEnergyModelDigits-Spring-2027.ipynb) · [Energy landscape comparison](L7c/CHEME-5820-L7c-Advanced-EnergyLandscapeComparison-Spring-2027.ipynb) · [Langevin convergence](L7c/CHEME-5820-L7c-Advanced-LangevinConvergence-Spring-2027.ipynb) |
| L7d | Thu. | Stochastic attention in modern Hopfield networks | [Lab](L7d/CHEME-5820-L7d-Lab-StochasticAttention-Spring-2027.ipynb) |

The dates will be added when the Cornell Registrar posts the Spring 2027 calendar.

## Read first from CHEME 5800

None this week.

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L7b | Load a restricted Boltzmann machine trained on handwritten digits, sample its hidden and visible layers, and count the wrong pixels in its reconstructions of corrupted test digits | The three discussion activities, your partner's name, and the check-in number |
| L7d | Retrieve corrupted digits with deterministic and stochastic attention, measure the retrieval accuracy at several inverse temperatures, and generate new digits at three inverse temperatures | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 7 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-07/runtests.jl
```
