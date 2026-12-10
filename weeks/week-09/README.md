# Week 9 — Word embeddings: bag of words, CBOW, and skip-gram

Week 9 turns words into vectors. The L9a lecture builds count-based representations of text (bag
of words, term frequency-inverse document frequency, and pointwise mutual information), and then
the continuous bag of words (CBOW) model, which learns dense word embeddings by predicting a word
from its context. The L9b lab uses a CBOW model trained on a chemistry corpus to solve word
analogies by vector arithmetic. The L9c lecture introduces the skip-gram model, which predicts the
context words from a target word, and negative sampling, a contrastive objective that trains a
classifier to separate observed word pairs from noise pairs. The L9c lecture closes with GloVe,
which fits word vectors to the logarithms of the co-occurrence counts of the whole corpus. The L9d
lab compares skip-gram models trained with the full softmax and with negative sampling, and
compares their embeddings with CBOW embeddings.

The L9b and L9d labs read the same chemistry corpus, `data/chemistry-corpus.txt` in each lab
folder, which holds 767 sentences. The L9b lab loads the trained CBOW model in
`L9b/data/cbow_model.jld2`. The L9d lab loads the trained full softmax skip-gram, negative sampling
skip-gram, and CBOW models in `L9d/data`. The L9a and L9c examples write their small corpora in the
notebooks.

## Learning objectives

By the end of the week, students should be able to:

1. explain how bag of words, term frequency-inverse document frequency, and pointwise mutual information represent text as count vectors, and how the CBOW model learns dense word embeddings by predicting a word from its context;
2. find the nearest neighbors of a word in a trained CBOW model, and test whether vector arithmetic on the embeddings solves word analogies;
3. explain how the skip-gram model predicts context words from a target word, how negative sampling trains a classifier that separates observed word pairs from noise pairs, and how GloVe fits word vectors to the logarithms of co-occurrence counts; and
4. compare the loss curves and the nearest neighbors of skip-gram models trained with the full softmax and with negative sampling, and compare their embeddings with CBOW embeddings.

## Class-meeting sequence

| Meeting | Day | Topic | Notebooks |
|---|---|---|---|
| L9a | Mon. | Bag of words and CBOW | [Lecture](L9a/CHEME-5820-L9a-Lecture-BagOfWordsAndCBOW-Spring-2027.ipynb) · [Bag of words example](L9a/CHEME-5820-L9a-Example-BagOfWords-Spring-2027.ipynb) · [CBOW example](L9a/CHEME-5820-L9a-Example-CBOW-Spring-2027.ipynb) · [CBOW stochastic gradient descent](L9a/CHEME-5820-L9a-Advanced-CBOWStochasticGradientDescent-Spring-2027.ipynb) |
| L9b | Tue. | Word analogies with CBOW embeddings | [Lab](L9b/CHEME-5820-L9b-Lab-CBOWAnalogies-Spring-2027.ipynb) |
| L9c | Wed. | Skip-gram, negative sampling, and GloVe | [Lecture](L9c/CHEME-5820-L9c-Lecture-SkipGramAndGloVe-Spring-2027.ipynb) · [Skip-gram example](L9c/CHEME-5820-L9c-Example-SkipGram-Spring-2027.ipynb) · [Skip-gram gradient descent](L9c/CHEME-5820-L9c-Advanced-SkipGramGradientDescent-Spring-2027.ipynb) · [GloVe example](L9c/CHEME-5820-L9c-Example-GloVe-Spring-2027.ipynb) · [GloVe and AdaGrad](L9c/CHEME-5820-L9c-Advanced-GloVeAdaGrad-Spring-2027.ipynb) |
| L9d | Thu. | Skip-gram word embeddings | [Lab](L9d/CHEME-5820-L9d-Lab-SkipGram-Spring-2027.ipynb) |

The dates will be added when the Cornell Registrar posts the Spring 2027 calendar.

## Read first from CHEME 5800

None this week.

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L9b | Load the trained CBOW model, project the embeddings onto two principal components, find the nearest neighbors of chemistry words, and test six word analogies by vector arithmetic | The three discussion activities, your partner's name, and the check-in number |
| L9d | Build the skip-gram training pairs, load the skip-gram models trained with the full softmax and with negative sampling, compare their loss curves, and compare the nearest neighbors of acid in the two models | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 9 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-09/runtests.jl
```
