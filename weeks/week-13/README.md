# Week 13 — Transformers and structured state space (S4) models

Week 13 covers transformers and structured state space (S4) models. The L13a lecture shows that
self-attention is the modern Hopfield update of L6a with learned queries, keys, and values. The
lecture then builds a transformer block from multi-head attention, layer normalization, a
feedforward network, and residual connections, and stacks the blocks into a GPT-style decoder that
predicts the next token of a text. The L13b lab loads NanoGPT, a small GPT-style decoder trained on
the characters of the Tiny Shakespeare corpus, and samples text from it with greedy, temperature,
and top-k decoding.

The L13c lecture builds a language model without attention. The lecture replaces the fixed memory of
a linear state space model with a memory that is learned from data, shows that one layer is both a
recurrence and a convolution, and stacks the layers into a deep S4 model. The L13c example compares
a trained deep S4 model with the NanoGPT model of the L13b lab.

The L13d lab compares four emulators of the
Chylla–Haase polymerization reactor. The batch records and three trained models are in `L13d/data/`.
Students fit the fourth model by ridge regression.

The L13a sentiment example generates its own synthetic product reviews and reads the GloVe word
vectors of the review words from `L13a/data/glove.6B.100d-reviews.txt`. The NanoGPT notebooks read
the Tiny Shakespeare corpus from `data/input.txt` in each meeting folder. The L13a NanoGPT example
loads its trained model from `L13a/data/nanogpt_d64_h4_l2_c128.jld2`, and the L13b lab loads its
trained model from `L13b/data/nanogpt_d64_h8_l4_c128.jld2`. The L13c example loads a copy of the L13b
model, and loads its deep S4 model from `L13c/data/s4lm_d64_m32_l4_c128.jld2`.

## Learning objectives

By the end of the week, students should be able to:

1. show that one step of the modern Hopfield update is one attention step, and compute the queries, keys, values, and multi-head attention of a sequence of token embeddings;
2. assemble a transformer block and a GPT-style decoder, count their parameters, and explain how the causal mask lets the decoder train on every next-token prediction of a sequence in one forward pass;
3. generate text from a character-level GPT-style decoder with greedy, temperature, and top-k sampling, and read the causal mask in the attention weights of a trained head; and
4. compute one state space layer as a recurrence and as a convolution, explain why the layer is stable for any value of its parameters, and compare a deep S4 model with a transformer of about the same size.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L13a | Mon. Apr. 19 | Transformers | [Lecture](L13a/CHEME-5820-L13a-Lecture-Transformers-Spring-2027.ipynb) · [Attention sentiment example](L13a/CHEME-5820-L13a-Example-AttentionSentiment-Spring-2027.ipynb) · [Self-attention derivation](L13a/CHEME-5820-L13a-Derivation-Attention-Spring-2027.ipynb) · [NanoGPT example](L13a/CHEME-5820-L13a-Example-NanoGPTShakespeare-Spring-2027.ipynb) |
| L13b | Tue. Apr. 20 | Training a NanoGPT on the Tiny Shakespeare corpus | [Lab](L13b/CHEME-5820-L13b-Lab-NanoGPT-Spring-2027.ipynb) |
| L13c | Wed. Apr. 21 | Structured state space (S4) models | [Lecture](L13c/CHEME-5820-L13c-Lecture-StructuredStateSpaceModels-Spring-2027.ipynb) · [Language model example](L13c/CHEME-5820-L13c-Example-S4LanguageModel-Spring-2027.ipynb) · [Advanced: kernel gradient](L13c/CHEME-5820-L13c-Advanced-KernelGradient-Spring-2027.ipynb) |
| L13d | Thu. Apr. 22 | Forecasting a Polymerization Reactor with S4 | [Lab](L13d/CHEME-5820-L13d-Lab-ReactorForecasts-Spring-2027.ipynb) · [Lab solution](L13d/CHEME-5820-L13d-Lab-ReactorForecastsSolution-Spring-2027.ipynb) |

## Read first from CHEME 5800

The L13c lecture builds on this CHEME 5800 Fall 2026 meeting.

| Meeting | CHEME 5800 meeting | What it covers |
|---|---|---|
| L13c | [L15c](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-15/L15c) | Linear state space models with fixed state and input matrices, their discretization, and the fit of the output matrix by ridge regression |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L13b | Load the saved NanoGPT model, compare the text that greedy, temperature, and top-k sampling generate from it, read its validation loss, and plot the attention weights of one head | The three discussion activities, your partner's name, and the check-in number |
| L13d | Measure the memory of a mode and compare four forecasts of reactor and coolant temperatures | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia Setup.jl
```

Then validate week 13 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-13/runtests.jl
```
