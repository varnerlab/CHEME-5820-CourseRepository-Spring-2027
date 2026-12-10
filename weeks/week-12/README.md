# Week 12 — Recurrent neural networks and long short-term memory networks

Week 12 covers neural networks for sequences. The L12a lecture introduces recurrent neural networks
(RNNs), which carry a hidden state from one time step to the next, and explains why training by
backpropagation through time makes gradients vanish or explode over long sequences. The L12b lab
trains an Elman RNN to forecast the thrombin generation of patients with hemophilia A, at Factor
VIII (FVIII) levels from 0.5% to 100% of normal. The L12c lecture introduces long short-term memory
(LSTM) networks and gated recurrent units (GRUs), whose gates control what the network keeps from
one time step to the next. The L12d lab trains an LSTM to forecast the seven states of a fed-batch
Chinese hamster ovary (CHO) cell bioreactor that produces a monoclonal antibody.

The notebooks simulate their own data. The L12a and L12b notebooks simulate thrombin generation with
the `HockinMannModel` module of the course package, and the L12c and L12d notebooks simulate the
bioreactor with the kinetic model in each meeting's `src` folder. The L12b lab loads its trained
Elman RNN from `L12b/data/elman_best_model.jld2`. The L12c example and the L12d lab load their
trained LSTMs from `L12c/data/lstm_best_model.jld2` and `L12d/data/lstm_best_model.jld2`.

## Learning objectives

By the end of the week, students should be able to:

1. write down the Elman RNN equations, count the parameters of an RNN, and explain why backpropagation through time makes gradients vanish or explode over long sequences;
2. train an Elman RNN with teacher forcing, and forecast thrombin generation curves by autoregressive rollout from the first value of each curve;
3. write down the gate equations of an LSTM and a GRU, and explain how the additive cell state update of the LSTM keeps gradients from vanishing; and
4. forecast the seven states of a fed-batch CHO bioreactor with an LSTM, and compare the forecast final antibody titer with the simulated titer.

## Class-meeting sequence

| Meeting | Day | Topic | Notebooks |
|---|---|---|---|
| L12a | Mon. | Recurrent neural networks | [Lecture](L12a/CHEME-5820-L12a-Lecture-RecurrentNeuralNetworks-Spring-2027.ipynb) · [Thrombin forecast example](L12a/CHEME-5820-L12a-Example-RNNTimeSeries-Spring-2027.ipynb) · [Backpropagation through time derivation](L12a/CHEME-5820-L12a-Derivation-BackpropagationThroughTime-Spring-2027.ipynb) · [Coagulation model simulation](L12a/CHEME-5820-L12a-Advanced-CoagulationSimulation-Spring-2027.ipynb) |
| L12b | Tue. | Forecasting thrombin generation in hemophilia A with an Elman RNN | [Lab](L12b/CHEME-5820-L12b-Lab-ThrombinRNN-Spring-2027.ipynb) · [Lab solution](L12b/CHEME-5820-L12b-Lab-ThrombinRNNSolution-Spring-2027.ipynb) |
| L12c | Wed. | Long short-term memory networks | [Lecture](L12c/CHEME-5820-L12c-Lecture-LSTM-Spring-2027.ipynb) · [Bioreactor forecast example](L12c/CHEME-5820-L12c-Example-LSTMBioreactor-Spring-2027.ipynb) · [Bioreactor model simulation](L12c/CHEME-5820-L12c-Advanced-BioreactorSimulation-Spring-2027.ipynb) |
| L12d | Thu. | Forecasting a fed-batch bioreactor with an LSTM | [Lab](L12d/CHEME-5820-L12d-Lab-LSTMBioreactor-Spring-2027.ipynb) · [Lab solution](L12d/CHEME-5820-L12d-Lab-LSTMBioreactorSolution-Spring-2027.ipynb) |

The dates will be added when the Cornell Registrar posts the Spring 2027 calendar.

## Read first from CHEME 5800

None this week.

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L12b | Simulate thrombin generation curves at 50 FVIII levels, train an Elman RNN with teacher forcing or load the saved model, and compare the forecast peak height and peak time of each test patient with the simulated values | The three discussion activities, your partner's name, and the check-in number |
| L12d | Simulate 50 bioreactor runs with glucose-triggered feed policies, load the saved LSTM, and compare the forecast final antibody titer of each test run with the simulated titer | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 12 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-12/runtests.jl
```
