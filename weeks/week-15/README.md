# Week 15 — Graph neural networks and a calibrated decision model for bioreactor runs

Week 15 covers graph neural networks. The L15a lecture builds the message-passing layer, in which
each node of a graph updates its feature vector from the feature vectors of its neighbors. The
lecture then compares three message-passing layers: the graph convolutional network (GCN),
GraphSAGE, and the graph attention network (GAT). The L15a example applies untrained GCN layers to
Zachary's Karate Club network. Two layers already separate the club's two factions, and a deep stack
of layers makes the embeddings of all the nodes alike. The L15b lab trains a GraphSAGE-style network
to classify the 188 molecules of the MUTAG dataset by their mutagenic effect. The L15c and L15d
meetings on a calibrated decision model for bioreactor runs will be posted later in the term.

The L15a example builds Zachary's Karate Club network with the `Graphs.jl` package. The L15b lab
reads the MUTAG molecules of the [TUDataset collection](https://chrsmrrs.github.io/datasets/) from
`L15b/data/mutag.jld2`, and loads the results of its hyperparameter sweep from
`L15b/data/L15b_sweep_results.jld2`.

## Learning objectives

By the end of the week, students should be able to:

1. represent a graph by its adjacency matrix and node features, and write one message-passing layer in the GCN, GraphSAGE, and GAT forms;
2. build the symmetric-normalized propagation matrix of a graph, and explain why a deep stack of GCN layers oversmooths the node embeddings; and
3. train a message-passing network to classify molecular graphs, and compare the mean and max pooling readouts of the network.

## Class-meeting sequence

| Meeting | Day | Topic | Notebooks |
|---|---|---|---|
| L15a | Mon. | Graph neural networks | [Lecture](L15a/CHEME-5820-L15a-Lecture-GraphNeuralNetworks-Spring-2027.ipynb) · [Karate Club GCN example](L15a/CHEME-5820-L15a-Example-GraphNeuralNetworks-Spring-2027.ipynb) |
| L15b | Tue. | Classifying the MUTAG molecules with a graph neural network | [Lab](L15b/CHEME-5820-L15b-Lab-MUTAGGraphNetwork-Spring-2027.ipynb) · [Lab solution](L15b/CHEME-5820-L15b-Lab-MUTAGGraphNetworkSolution-Spring-2027.ipynb) |
| L15c | Wed. | A calibrated decision model for bioreactor runs | Posted later in the term |
| L15d | Thu. | Lab | Posted later in the term |

The dates will be added when the Cornell Registrar posts the Spring 2027 calendar.

## Read first from CHEME 5800

The L15a lecture builds on this CHEME 5800 Fall 2026 meeting.

| Meeting | CHEME 5800 meeting | What it covers |
|---|---|---|
| L15a | [L4a](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-04/L4a) | Graph representations by edge lists, adjacency lists, and the adjacency matrix, the input that the L15a lecture gives a graph neural network |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L15b | Train a message-passing network to classify the MUTAG molecules, compare the test accuracies of mean and max pooling over five random seeds, and read the results of a hyperparameter sweep | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 15 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-15/runtests.jl
```
