# Week 5 — K-nearest neighbors and classical Hopfield networks

Week 5 covers two methods that store examples and compare new data with them: K-nearest neighbors
(KNN) classification and classical Hopfield networks. The L5a lecture classifies a point by the labels of
the stored examples most similar to it, with distances and with kernel similarities. The L5b lab
classifies chemicals as readily biodegradable or not with a weighted kernelized KNN model.

The L5c lecture develops the McCulloch–Pitts neuron, Hebbian learning, and memory retrieval by
asynchronous updates, and its example recovers stored black-and-white images from corrupted copies.
The L5d lab builds a Hopfield network classifier for handwritten digits with Hebbian and
pseudo-inverse weights. The lab uses the digit file `data/usps-digits.jld2`, which holds 7,291 images
of handwritten digits from the USPS dataset, each 16 × 16 pixels.

## Learning objectives

By the end of the week, students should be able to:

1. classify data with K-nearest neighbors, using a distance or a kernel similarity;
2. choose the number of neighbors and the kernel parameter of a KNN model from the test accuracy, precision, and recall;
3. describe the McCulloch–Pitts neuron, and encode binary patterns in a classical Hopfield network with the Hebbian learning rule;
4. explain why asynchronous updates lower the network energy until the state stops changing, and why that state need not be the intended memory;
5. recover stored images from corrupted copies, and relate the recall success to the number of stored memories; and
6. classify handwritten digits with Hebbian and pseudo-inverse weights, and relate the classification errors to the correlation between the stored digit images.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L5a | Mon. Feb. 22 | K-nearest neighbors classification | [Lecture](L5a/CHEME-5820-L5a-Lecture-KNNClassification-Spring-2027.ipynb) · [Example](L5a/CHEME-5820-L5a-Example-KernelizedKNN-Spring-2027.ipynb) · [Advanced](L5a/CHEME-5820-L5a-Advanced-ConcentrationOfDistances-Spring-2027.ipynb) |
| L5b | Tue. Feb. 23 | K-nearest neighbors classification of chemicals | [Lab](L5b/CHEME-5820-L5b-Lab-KNNBiodegradation-Spring-2027.ipynb) |
| L5c | Wed. Feb. 24 | Classical Hopfield networks | [Lecture](L5c/CHEME-5820-L5c-Lecture-ClassicalHopfieldNetworks-Spring-2027.ipynb) · [Example](L5c/CHEME-5820-L5c-Example-ClassicalHopfieldNetworks-Spring-2027.ipynb) · [Convergence and Hebbian learning proofs](L5c/CHEME-5820-L5c-Advanced-HebbianLearningProof-Spring-2027.ipynb) · [Numerical verification](L5c/CHEME-5820-L5c-Advanced-ConvergenceVerification-Spring-2027.ipynb) |
| L5d | Thu. Feb. 25 | A Hopfield network classifier for handwritten digits | [Lab](L5d/CHEME-5820-L5d-Lab-HopfieldClassifier-Spring-2027.ipynb) · [Lab solution](L5d/CHEME-5820-L5d-Lab-HopfieldClassifierSolution-Spring-2027.ipynb) |

## Read first from CHEME 5800

None this week.

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L5b | Split the QSAR chemicals into training and test sets, classify the test chemicals with a weighted kernelized KNN model, and sweep the number of neighbors and the kernel parameter | The three discussion activities, your partner's name, and the check-in number |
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
