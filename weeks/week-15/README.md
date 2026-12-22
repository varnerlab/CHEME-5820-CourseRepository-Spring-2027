# Week 15 — Graph neural networks and a calibrated decision model for polymerization batches

The L15a lecture builds the message-passing layer, in which
each node of a graph updates its feature vector from the feature vectors of its neighbors. The
lecture compares the graph convolutional network (GCN), GraphSAGE and the graph attention
network (GAT).

The L15a example applies untrained GCN layers to
Zachary's Karate Club network. Two layers already separate the club's two factions, and a deep stack
of layers makes the embeddings of all the nodes alike. The L15b lab trains a GraphSAGE-style network
to classify the 188 molecules of the MUTAG dataset by their mutagenic effect.

The L15c example trains three decision heads on a synthetic shift log for a polymerization reactor.
Students compare two frozen language models on entries with familiar and new wording.

In L15d, students use the first 40 minutes of a batch and the feed schedule to predict whether
the reactor will hold temperature. They fit the heads on early batches after cleaning and check
the probabilities on fifth batches, when wall fouling is greatest.

The L15a example builds Zachary's Karate Club network with the `Graphs.jl` package. The L15b lab
reads the MUTAG molecules of the [TUDataset collection](https://chrsmrrs.github.io/datasets/) from
`L15b/data/mutag.jld2`, and loads the results of its hyperparameter sweep from
`L15b/data/L15b_sweep_results.jld2`.

The L15c example reads 600 shift-log entries, written for the
course, from `L15c/data/log-entries.csv`. It reads the vectors that two language models gave for the
entries from `L15c/data/log-vectors.jld2`. L15d loads the frozen L14d model from
`L15d/data/reactor-jepa.jld2`.

## Learning objectives

By the end of the week, students should be able to:

1. represent a graph by its adjacency matrix and node features, and write one message-passing layer in the GCN, GraphSAGE, and GAT forms;
2. build the symmetric-normalized propagation matrix of a graph, and explain why a deep stack of GCN layers oversmooths the node embeddings;
3. train a message-passing network to classify molecular graphs, and compare the mean and max pooling readouts of the network; and
4. fit decision heads on a frozen representation and check their calibration when the wording or the operating conditions change.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L15a | Mon. May 3 | Graph neural networks | [Lecture](L15a/CHEME-5820-L15a-Lecture-GraphNeuralNetworks-Spring-2027.ipynb) · [Karate Club GCN example](L15a/CHEME-5820-L15a-Example-GraphNeuralNetworks-Spring-2027.ipynb) |
| L15b | Tue. May 4 | Classifying the MUTAG molecules with a graph neural network | [Lab](L15b/CHEME-5820-L15b-Lab-MUTAGGraphNetwork-Spring-2027.ipynb) · [Lab solution](L15b/CHEME-5820-L15b-Lab-MUTAGGraphNetworkSolution-Spring-2027.ipynb) |
| L15c | Wed. May 5 | A decision model for the polymerization reactor shift log | [Lecture](L15c/CHEME-5820-L15c-Lecture-DecisionModels-Spring-2027.ipynb) · [Shift log example](L15c/CHEME-5820-L15c-Example-ShiftLogDecisions-Spring-2027.ipynb) |
| L15d | Thu. May 6 | Calibrating Decisions as the Reactor Wall Fouls | [Lab](L15d/CHEME-5820-L15d-Lab-BatchDecisions-Spring-2027.ipynb) · [Lab solution](L15d/CHEME-5820-L15d-Lab-BatchDecisionsSolution-Spring-2027.ipynb) |

## Read first from CHEME 5800

The L15a lecture builds on this CHEME 5800 Fall 2026 meeting.

| Meeting | CHEME 5800 meeting | What it covers |
|---|---|---|
| L15a | [L4a](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-04/L4a) | Graph representations by edge lists, adjacency lists, and the adjacency matrix, the input that the L15a lecture gives a graph neural network |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L15b | Train a message-passing network to classify the MUTAG molecules, compare the test accuracies of mean and max pooling over five random seeds, and read the results of a hyperparameter sweep | The three discussion activities, your partner's name, and the check-in number |
| L15d | Train three decision heads on early batches and evaluate calibration on the fifth batch since cleaning | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia Setup.jl
```

Then validate week 15 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-15/runtests.jl
```
