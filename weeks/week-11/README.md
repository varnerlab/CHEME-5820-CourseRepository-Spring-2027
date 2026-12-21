# Week 11 — Spiking networks and autoencoders

Week 11 covers two kinds of neural networks. The L11a lecture introduces spiking neural networks,
built from leaky integrate-and-fire (LIF) neurons that pass binary spikes instead of continuous
activations. The L11a lecture closes with the Hebbian Memory Network (H-Mem), which stores
key-value pairs in one shot with a Hebbian write rule. The L11b lab stores MNIST digit images in a
spiking H-Mem network and recalls each digit from its key. The L11c lecture introduces
autoencoders, networks trained to reconstruct their input through a bottleneck layer, and compares
linear autoencoders with principal component analysis (PCA). The L11d lab uses an autoencoder
trained on the Olivetti faces to morph between faces and to transfer facial attributes by vector
arithmetic on the codes.

The L11b lab reads 300 MNIST digit images, 30 of each digit, in `L11b/data/mnist`. The L11c example
loads 1,000 images of each digit from `data/mnist-digits-1000.jld2`. The L11d lab reads the 400
Olivetti faces in `L11d/data/olivetti_faces.csv` and their subjects in
`L11d/data/olivetti_targets.csv`, and it loads the trained autoencoder in
`L11d/data/autoencoder_d32.jld2`.

## Learning objectives

By the end of the week, students should be able to:

1. write down the LIF neuron model in continuous and discrete time, and explain how a Hebbian write rule on spike traces stores key-value pairs in one shot;
2. simulate a layer of LIF neurons driven by Poisson spike trains, store MNIST digit images in a spiking Hebbian memory, and measure how well the memory recalls each digit;
3. describe the encoder, the bottleneck, and the decoder of an autoencoder, explain why a linear autoencoder learns the same subspace as PCA, and describe denoising and sparse autoencoders; and
4. compare the face reconstructions of autoencoders with two code sizes, and use vector arithmetic on the codes to morph between faces and to transfer facial attributes.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L11a | Mon. Apr. 5 | Spiking neural networks | [Lecture](L11a/CHEME-5820-L11a-Lecture-SpikingNeuralNetworks-Spring-2027.ipynb) · [Hebbian memory example](L11a/CHEME-5820-L11a-Example-SpikingNeuralNetwork-Spring-2027.ipynb) |
| L11b | Tue. Apr. 6 | Spiking Hebbian memory on MNIST | [Lab](L11b/CHEME-5820-L11b-Lab-SpikingHebbianMemory-Spring-2027.ipynb) |
| L11c | Wed. Apr. 7 | Autoencoders | [Lecture](L11c/CHEME-5820-L11c-Lecture-Autoencoders-Spring-2027.ipynb) · [Digit autoencoder example](L11c/CHEME-5820-L11c-Example-AutoencoderDigits-Spring-2027.ipynb) · [The Adam optimizer](L11c/CHEME-5820-L11c-Advanced-Adam-Spring-2027.ipynb) |
| L11d | Thu. Apr. 8 | Face arithmetic with autoencoders | [Lab](L11d/CHEME-5820-L11d-Lab-FaceAutoencoder-Spring-2027.ipynb) |

## Read first from CHEME 5800

None this week.

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L11b | Encode numbers and pixels as Poisson spike trains, simulate a layer of LIF neurons, store random key-value spike pairs and MNIST digit images in a spiking Hebbian memory, and measure the correlation between each recalled digit and its original image as the number of stored images grows | The three discussion activities, your partner's name, and the check-in number |
| L11d | Load the trained face autoencoder, compare its reconstructions with PCA reconstructions, train a second autoencoder with a smaller code, morph between two faces, and transfer facial attributes by vector arithmetic on the codes | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 11 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-11/runtests.jl
```
