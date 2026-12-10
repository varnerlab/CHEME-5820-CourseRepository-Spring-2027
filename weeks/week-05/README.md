# Week 5 — Classical Hopfield networks

Week 5 starts the study of artificial neural networks with classical Hopfield networks, which store
binary images as the minima of an energy function. The first two class days of the week fall in the
February break. The L5c lecture develops the McCulloch–Pitts neuron, Hebbian learning, and memory
retrieval by asynchronous updates, and its example recovers stored black-and-white images from
corrupted copies. The L5d lab builds a Hopfield network classifier for handwritten digits with
Hebbian and pseudo-inverse weights. The lab uses the digit file `data/usps-digits.jld2`, which holds
7,291 images of handwritten digits from the USPS dataset, each 16 × 16 pixels.

## Learning objectives

By the end of the week, students should be able to:

1. describe the McCulloch–Pitts neuron, and encode binary patterns in a classical Hopfield network with the Hebbian learning rule;
2. explain why asynchronous updates lower the network energy until the state stops changing, and why that state need not be the intended memory;
3. recover stored images from corrupted copies, and relate the recall success to the number of stored memories; and
4. classify handwritten digits with Hebbian and pseudo-inverse weights, and relate the classification errors to the correlation between the stored digit images.

## Class-meeting sequence

| Meeting | Day | Topic | Notebooks |
|---|---|---|---|
| L5a | Mon. | No class (February break) | |
| L5b | Tue. | No class (February break) | |
| L5c | Wed. | Classical Hopfield networks | [Lecture](L5c/CHEME-5820-L5c-Lecture-ClassicalHopfieldNetworks-Spring-2027.ipynb) · [Example](L5c/CHEME-5820-L5c-Example-ClassicalHopfieldNetworks-Spring-2027.ipynb) · [Convergence and Hebbian learning proofs](L5c/CHEME-5820-L5c-Advanced-HebbianLearningProof-Spring-2027.ipynb) · [Numerical verification](L5c/CHEME-5820-L5c-Advanced-ConvergenceVerification-Spring-2027.ipynb) |
| L5d | Thu. | A Hopfield network classifier for handwritten digits | [Lab](L5d/CHEME-5820-L5d-Lab-HopfieldClassifier-Spring-2027.ipynb) · [Lab solution](L5d/CHEME-5820-L5d-Lab-HopfieldClassifierSolution-Spring-2027.ipynb) |

The dates will be added when the Cornell Registrar posts the Spring 2027 calendar.

## Read first from CHEME 5800

None this week.

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L5d | Store USPS digit images in a classical Hopfield network, recover corrupted and unseen digits with Hebbian and pseudo-inverse weights, and classify every test image with both models | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 5 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-05/runtests.jl
```
