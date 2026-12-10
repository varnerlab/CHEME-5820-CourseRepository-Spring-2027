# Week 6 — Modern Hopfield networks, attention, and Boltzmann machines

Week 6 extends associative memory to modern Hopfield networks, whose softmax retrieval update is the
single-head attention mechanism, and then turns to Boltzmann machines. The L6a lecture develops the
log-sum-exp energy and the softmax retrieval update, and its example stores grayscale cartoon face
images and shows how the inverse temperature decides whether a partial copy recovers the stored
face. The L6b lab stores the daily growth rates of 424 tickers in a modern Hopfield network and uses
the network to generate synthetic market days. The L6c lecture introduces Boltzmann machines and the
Boltzmann distribution, and the L6d lab samples a three-node Boltzmann machine and trains it on two
patterns. The L6a example reads the 250 face images in `L6a/images`, each 200 × 200 pixels. The L6b
notebooks read the market file `data/sp500-daily-vwap-2014-2024.jld2`, which holds the daily
volume-weighted average share price of each ticker from 2014 to 2024.

## Learning objectives

By the end of the week, students should be able to:

1. explain how the log-sum-exp energy and the softmax update of a modern Hopfield network store and recover continuous patterns, and relate the softmax update to single-head attention;
2. explain how the inverse temperature β moves a modern Hopfield network between recovering one stored memory and blending several, and use the network to generate synthetic market growth rates;
3. compute the Boltzmann distribution of a small Boltzmann machine, sample the machine with Gibbs sampling, and compare the sample frequencies with the exact probabilities; and
4. explain how gradient ascent training moves the probability of a Boltzmann machine onto its training patterns, and why each training step needs samples from the stationary distribution.

## Class-meeting sequence

| Meeting | Day | Topic | Notebooks |
|---|---|---|---|
| L6a | Mon. | Modern Hopfield networks and single-head attention | [Lecture](L6a/CHEME-5820-L6a-Lecture-ModernHopfieldNetworks-Spring-2027.ipynb) · [Example](L6a/CHEME-5820-L6a-Example-ModernHopfieldNetwork-Spring-2027.ipynb) · [Convergence proof](L6a/CHEME-5820-L6a-Advanced-ConvergenceAttentionProof-Spring-2027.ipynb) |
| L6b | Tue. | A modern Hopfield network as a synthetic market data generator | [Lab](L6b/CHEME-5820-L6b-Lab-HopfieldMarketGenerator-Spring-2027.ipynb) · [Synthetic market data example](L6b/CHEME-5820-L6b-Example-SyntheticMarketData-Spring-2027.ipynb) · [Generative sampler method](L6b/CHEME-5820-L6b-Advanced-GenerativeSamplerMethod-Spring-2027.ipynb) |
| L6c | Wed. | Boltzmann machines | [Lecture](L6c/CHEME-5820-L6c-Lecture-BoltzmannMachines-Spring-2027.ipynb) · [Example](L6c/CHEME-5820-L6c-Example-SmallBoltzmannMachine-Spring-2027.ipynb) · [Training algorithm](L6c/CHEME-5820-L6c-Advanced-TrainingBoltzmannMachines-Spring-2027.ipynb) |
| L6d | Thu. | Sampling and training a small Boltzmann machine | [Lab](L6d/CHEME-5820-L6d-Lab-SmallBoltzmannMachine-Spring-2027.ipynb) |

The dates will be added when the Cornell Registrar posts the Spring 2027 calendar.

## Read first from CHEME 5800

None this week.

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L6b | Store the daily market growth rates in a modern Hopfield network, recover a corrupted market day, and generate a year of synthetic growth rates at two inverse temperatures | The three discussion activities, your partner's name, and the check-in number |
| L6d | Sample a three-node Boltzmann machine, compare the sample frequencies with the exact Boltzmann probabilities, and train the machine on two patterns | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 6 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-06/runtests.jl
```
