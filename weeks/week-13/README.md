# Week 13 — Transformers and structured state space (S4) models

Week 13 covers transformers. The L13a lecture shows that self-attention is the modern Hopfield
update of L6a with learned queries, keys, and values. The lecture then builds a transformer block
from multi-head attention, layer normalization, a feedforward network, and residual connections,
and stacks the blocks into a GPT-style decoder that predicts the next token of a text. The L13b lab
loads NanoGPT, a small GPT-style decoder trained on the characters of the Tiny Shakespeare corpus,
and samples text from it with greedy, temperature, and top-k decoding. The L13c and L13d meetings
on structured state space (S4) models will be posted later in the term.

The L13a sentiment example generates its own synthetic product reviews and reads the GloVe word
vectors of the review words from `L13a/data/glove.6B.100d-reviews.txt`. The NanoGPT notebooks read
the Tiny Shakespeare corpus from `data/input.txt` in each meeting folder. The L13a NanoGPT example
loads its trained model from `L13a/data/nanogpt_d64_h4_l2_c128.jld2`, and the L13b lab loads its
trained model from `L13b/data/nanogpt_d64_h8_l4_c128.jld2`.

## Learning objectives

By the end of the week, students should be able to:

1. show that one step of the modern Hopfield update is one attention step, and compute the queries, keys, values, and multi-head attention of a sequence of token embeddings;
2. assemble a transformer block and a GPT-style decoder, count their parameters, and explain how the causal mask lets the decoder train on every next-token prediction of a sequence in one forward pass; and
3. generate text from a character-level GPT-style decoder with greedy, temperature, and top-k sampling, and read the causal mask in the attention weights of a trained head.

## Class-meeting sequence

| Meeting | Day | Topic | Notebooks |
|---|---|---|---|
| L13a | Mon. | Transformers | [Lecture](L13a/CHEME-5820-L13a-Lecture-Transformers-Spring-2027.ipynb) · [Attention sentiment example](L13a/CHEME-5820-L13a-Example-AttentionSentiment-Spring-2027.ipynb) · [Self-attention derivation](L13a/CHEME-5820-L13a-Derivation-Attention-Spring-2027.ipynb) · [NanoGPT example](L13a/CHEME-5820-L13a-Example-NanoGPTShakespeare-Spring-2027.ipynb) |
| L13b | Tue. | Training a NanoGPT on the Tiny Shakespeare corpus | [Lab](L13b/CHEME-5820-L13b-Lab-NanoGPT-Spring-2027.ipynb) |
| L13c | Wed. | Structured state space (S4) models | Posted later in the term |
| L13d | Thu. | Lab | Posted later in the term |

The dates will be added when the Cornell Registrar posts the Spring 2027 calendar.

## Read first from CHEME 5800

None this week.

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L13b | Load the saved NanoGPT model, compare the text that greedy, temperature, and top-k sampling generate from it, read its validation loss, and plot the attention weights of one head | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 13 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-13/runtests.jl
```
