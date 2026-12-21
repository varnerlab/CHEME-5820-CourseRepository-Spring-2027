# CHEME 5820 Spring 2027: Course Repository Design

**Date:** 2026-12-09. **Status:** approved by the instructor on 2026-12-09.

## 1. Purpose

CHEME 5820 Spring 2027 moves the lectures and labs into one repository,
`varnerlab/CHEME-5820-CourseRepository-Spring-2027`, built the way the CHEME 5800 Fall 2026
repository is built. In Spring 2026 the lectures and the labs lived in two separate repositories.

The topics change in three ways:

* **CHEME 5820 builds on CHEME 5800.** CHEME 5800 Fall 2026 now teaches eigenvalue methods, the
  singular value decomposition (SVD), ordinary least squares, ridge regression, the Perceptron,
  logistic regression, bandits, Markov decision processes, Q-learning, deep Q-learning, and
  HiPPO-LegS state space models. When CHEME 5820 covers one of these topics, it starts where CHEME
  5800 stopped. It never repeats a CHEME 5800 notebook, dataset, and task unchanged.
* **The second half leaves transformers behind.** The instructor regards transformers as a method
  that works without a principled reason. Transformers get one lecture. The second half builds
  toward models that predict and decide in an embedding space: trained structured state space
  models (S4), the joint embedding predictive architecture (JEPA), a fast decision model in the
  style of TypeSafe AI's JEV model, and planning with a learned world model.
* **The 2026 material stays wherever CHEME 5800 does not already cover it.** The energy-based
  thread (Hopfield networks, Boltzmann machines, Langevin sampling, stochastic attention), the
  embedding and sequence lectures, and the graph and spiking networks carry over.

## 2. Goals, non-goals, and anti-goals

**Goals**

* One repository with the lectures and labs of every week, released to students as weekly
  bundles, as CHEME 5800 does.
* Every CHEME 5820 meeting that covers a CHEME 5800 topic extends that topic, and the meeting's
  README links the CHEME 5800 notebooks a student needs to read first.
* A second half that ends with two capstone lecture-and-lab pairs on one bioreactor: a fast,
  calibrated decision model (System One) and planning with a learned world model (System Two).
* Every notebook runs on a student laptop, offline after setup, unless its week README says
  otherwise.
* Every lab session gets students talking: three short discussion activities in pairs, and a
  lab check-in that opens only with a code shown in the room (Section 5.4).

**Non-goals**

* Problem sets and the practicum. They live in separate repositories, as in CHEME 5800.
* Selective state space models such as Mamba. The instructor chose trained S4 models instead.
* Students calling the JEV API or running a large language model (LLM) themselves.
* Neural ordinary differential equations. They were offered and not chosen.
* Slide decks. CHEME 5800 has a slide workflow; CHEME 5820 adds slides only if the instructor
  asks.

**Anti-goals** (the course fails if any of these happen, even if everything runs)

* A meeting repeats a CHEME 5800 notebook, dataset, and task unchanged.
* A lab needs a GPU, a model that takes more than about five minutes to train on a laptop, or more
  than about fifteen minutes of training in all.
* Student work depends on a startup's API, its pricing, or its uptime.
* The second half turns into a course about transformers.

## 3. Constraints

* **Schedule.** The Cornell Registrar posted the Spring 2027 dates, and this design was updated to
  them on December 20, 2026. Instruction runs from Monday, January 25 to Tuesday, May 11. The
  February break takes the first two meetings of week 4 (February 15 and 16), spring break takes
  week 10 (March 29 to April 1), and week 16 has one lecture and one lab (May 10 and 11). Both
  breaks fall one week earlier than in the 2026 calendar that this design first followed.
* **Meeting names.** As in 2026 and in CHEME 5800, meetings `a` and `c` are lectures and meetings
  `b` and `d` are labs.
* **Software.** Julia 1.12 or later, Flux for neural networks, Jupyter notebooks in VS Code, and
  one pinned environment at the repository root. Python appears only on the instructor side (Section
  6.4).
* **Writing.** Every notebook follows the shared notebook style guide that CHEME 5800 uses
  (`../CHEME-5660-CourseRepository-Fall-2026/lectures/instructor/NOTEBOOK-STYLE-GUIDE.md`) and
  the prose-density rule in the CHEME 5800 `AGENTS.md`. Lecture and example notebooks have exactly
  three learning objectives and three key takeaways. The 2026 `rules.md` review workflow is
  superseded by that guide.

## 4. Approaches considered

### 4.1 Build order (the instructor chose option 3)

1. **Build all 16 weeks before January.** The semester would run on finished material, but 8 new
   lectures, 8 new labs, 6 reworked meetings, 33 kept meetings with their notebooks, and the
   release setup cannot be built and reviewed notebook by notebook in seven weeks.
2. **Build each week one to two weeks before its release, as CHEME 5800 did.** This matches the
   instructor's review pace, but the new late weeks form a chain (Section 6) that would then be
   built in April under deadline, and only one link of that chain has been tested.
3. **Hybrid (chosen).** Build the repository setup and weeks 0 to 4 before January, build the
   late-course chain as working code in January and February, and write and review every
   notebook in release order through the semester. Section 8 gives the three streams of work.

### 4.2 Extending S4 (the instructor chose the trained S4 models)

The CHEME 5800 L15c lecture promised: "In CHEME 5820, we'll stack many of these models as the
layers of a neural network, with nonlinear layers between them, and fit all the matrices to
data." Two ways keep that promise:

* **Selective state space models (Mamba).** The step and the input and output matrices depend on
  the current input. The instructor rejected this option.
* **Trained S4 models (chosen).** The instructor proposed two changes: learn the state matrix
  **A** and the input matrix **B**, and pass the output through a nonlinearity. Together they
  give a two-by-two comparison of fixed or learned memory against a linear or nonlinear output
  (Section 6.2).

### 4.3 What our JEV-style model reads (the instructor chose both, with the LLM step on the instructor side)

* **Bioreactor numbers.** The state is a run's assays, and each question in a fixed set has its
  own output head. The simulator gives every true answer for free.
* **Text.** The state is a shift note written from the same run, and the questions and options
  are English text. A frozen pretrained LLM reads the text, and small decision heads read the
  LLM's hidden vectors. This copies the most likely design of JEV.
* The lab does both. The instructor runs the LLM once and saves its hidden vectors, so students
  need no LLM and no Python. The CHEME 5820 NanoGPT is compared in an example notebook (Section
  6.4).

### 4.4 Where JEPA goes (proposed; the instructor did not object)

JEPA could be one topic after the autoencoders, or the end point of the second half. This design
makes JEPA the end point: contrastive learning, then JEPA, then a JEV-style decision model and
planning, both reading the JEPA embedding.

## 5. The course, week by week

### 5.1 Meeting plan

Source tags: **Keep** carries a 2026 notebook over, **Rework** revises a 2026 notebook, **New**
is built from scratch, and **Extends** names the CHEME 5800 Fall 2026 meetings that the meeting
builds on.

| Week | Lectures (a, c) | Labs (b, d) |
|---|---|---|
| 0 | Onboarding guide and system check (adapted from the CHEME 5800 week 0) | |
| 1 | L1a Course introduction, with a live demo of attention: one line of linear algebra restores digits, draws digits, and sits inside a small transformer. New. L1c K-means. Keep (2026 L1c). | L1b setup and system check. Rework (2026 L1b, with the CHEME 5800 week 0 system check). L1d K-means on heart-failure data. Keep (2026 L1d). |
| 2 | L2a Spectral clustering with the graph Laplacian. New; extends 5800 L4, L11a, L14a. L2c Linear discriminant analysis (LDA). Rework (2026 L3b derivation becomes a lecture); extends 5800 L7a. | L2b Spectral clustering against K-means on data that K-means cannot separate. New. L2d LDA on heart-disease data. Keep (2026 L3b lab). |
| 3 | L3a Softmax regression: maximum likelihood, cross-entropy, regularization, stochastic gradient descent. Rework (2026 L4a); extends 5800 L9c, L9d. L3c Calibration and decisions: reliability diagrams, proper scoring rules, temperature scaling, typed answers. New. | L3b Softmax regression against one-versus-rest. Rework (2026 L4b). L3d Calibrate a classifier and make decisions. New. |
| 4 | L4a no class (February break). L4c Kernels and kernel ridge regression, taught as the dual form of ridge regression. Keep (2026 L4c); extends 5800 L8c. | L4b no class. L4d Kernel regression. Keep (2026 L4d). |
| 5 | L5a K-nearest neighbors. Keep (2026 L5c). L5c Classical Hopfield networks. Keep (2026 L6a). | L5b K-nearest neighbors on QSAR data. Keep (2026 L5d). L5d Hopfield classifier. Keep (2026 L6b). |
| 6 | L6a Modern Hopfield networks and attention. Keep (2026 L6c). L6c Boltzmann machines. Keep (2026 L7a). | L6b Hopfield market generator. Keep (2026 L6d). L6d Small Boltzmann machine. Keep (2026 L7b). |
| 7 | L7a Restricted Boltzmann machines (RBMs). Keep (2026 L7c). L7c Energy methods: Langevin dynamics and stochastic attention, plus a new section on the joint energy-based model (JEM). Keep (2026 L8a). | L7b RBM trained with contrastive divergence. Keep (2026 L7d). L7d Stochastic attention. Keep (2026 L8b). |
| 8 | L8a Feedforward networks. Keep (2026 L8c). L8c Score-based diffusion: learn the score with a network, then sample with Langevin dynamics. New. | L8b Credit-score network. Keep (2026 L8d). L8d Diffusion sampler compared with stochastic attention, which needs no training. New. |
| 9 | L9a Bag of words and continuous bag of words (CBOW). Keep (2026 L9a). L9c Skip-gram, with negative sampling taught as a contrastive objective, and GloVe as a section. Rework (2026 L9c and L10a). | L9b CBOW analogies. Keep (2026 L9b). L9d Skip-gram. Keep (2026 L9d). |
| 10 | Spring break | Spring break |
| 11 | L11a Spiking networks. Keep (2026 L15a, moved). L11c Autoencoders. Keep (2026 L10c). | L11b Spiking Hebbian memory. Keep (2026 L15b, moved). L11d Face autoencoder. Keep (2026 L10d). |
| 12 | L12a Recurrent neural networks (RNNs). Keep (2026 L12a). L12c Long short-term memory (LSTM) networks. Keep (2026 L12c). | L12b Thrombin RNN. Keep (2026 L12b). L12d CHO bioreactor LSTM. Keep (2026 L12d). |
| 13 | L13a Transformers as stacked modern Hopfield retrieval. Rework (merges 2026 L13a and L13c). L13c Trained and deep S4 models. New; extends 5800 L8c, L14a, L15c, L15d. | L13b NanoGPT. Keep (2026 L13d). L13d S4 emulator of the fed-batch bioreactor. New. |
| 14 | L14a Contrastive learning and collapse. New. L14c JEPA. New. | L14b Contrastive learning. New. L14d JEPA on bioreactor runs. New. |
| 15 | L15a Graph neural networks (GNNs). Keep (2026 L15c); extends 5800 L4. L15c System One: let's build our own JEV. New. | L15b MUTAG GNN. Keep (2026 L15d). L15d Our own JEV on bioreactor runs. New. |
| 16 | L16a System Two: plan with a JEPA world model. New; replaces deep Q-learning. | L16b Plan a feed schedule in embedding space. New. |

Totals: 28 lecture meetings (15 kept, 4 reworked, 9 new) and 28 lab meetings (18 kept, 2
reworked, 8 new). Each kept lecture brings its 2026 example, advanced, derivation, and algorithm
notebooks along.

### 5.2 2026 material that drops out

Each of these repeats CHEME 5800 Fall 2026 material, or was replaced by a decision in this
design. The meeting READMEs link the CHEME 5800 notebook instead.

| 2026 material | Why it drops | Replacement |
|---|---|---|
| L2a, L2c eigendecomposition lectures (power iteration, QR iteration) | 5800 L14a computes eigenvalues by power and QR iteration | L2a spectral clustering |
| L2b PageRank lab | 5800 L11a computes stationary distributions by power iteration | L2b spectral clustering lab |
| L2d PCA by QR lab | 5800 L7a teaches principal component analysis by SVD | L2d LDA lab |
| L3a SVD lecture and its stoichiometric example | 5800 L7a and L7b use the same platelet model, `iAT_PLT_636` | none |
| L3c binary classification lecture and L3d XOR lab | 5800 L9a and L9b teach the Perceptron and the XOR pattern | L3a softmax regression |
| L10a GloVe lecture and L10b GloVe sentiment lab | the instructor asked to shrink GloVe | a section of L9c |
| L13b sarcasm lab | one transformer lecture needs one transformer lab | none |
| L14a, L14c HiPPO-LegS lectures and L14b, L14d labs | 5800 L15c and L15d teach HiPPO-LegS with the same bioreactor lab | L13c and L13d |
| L16a deep Q-learning lecture and L16b lab | 5800 L12c and L12d teach deep Q-learning | L16a and L16b planning |

### 5.3 New and reworked meetings

* **L1a course introduction.** The lecture sorts learning problems by what comes with the examples,
  maps the sixteen weeks, and explains the labs and the check-ins. It ends with a live demo of
  `X * softmax(β * X' * s)`, which uses the MNIST digits of weeks 3 and 7 and the trained NanoGPT of
  the L13b lab. Nothing trains during the demo.
* **L2a, L2b spectral clustering.** Spectral clustering combines three CHEME 5800 tools: graphs,
  eigenvectors, and K-means from L1c. The lab shows data that K-means cannot separate, such as
  concentric rings, and then clusters it from the eigenvectors of the graph Laplacian.
* **L2c LDA.** The 2026 L3b derivation notebook becomes the lecture. LDA is the supervised
  counterpart of the principal component analysis that CHEME 5800 L7a taught.
* **L3a, L3b softmax regression.** CHEME 5800 L9c and L9d fit binary logistic regression by
  gradient descent. CHEME 5820 adds several classes, the maximum likelihood view, cross-entropy,
  L1 and L2 regularization, and stochastic gradient descent. The lab compares the softmax model
  with the 2026 one-versus-rest lab on the same data.
* **L3c, L3d calibration and decisions.** CHEME 5800 L9d made decisions from predicted probabilities
  but did not test whether those probabilities were calibrated. L3c teaches reliability diagrams,
  the expected calibration error, proper scoring rules (log loss and the Brier score), and
  temperature scaling. It also introduces typed answers: a probability that a statement is true, a
  choice among named options, and a score on a scale. L15c returns to all three.
* **L7c, JEM section.** The logits of the L3a softmax classifier define an energy over inputs,
  which can be sampled with the Langevin dynamics of L7c (Grathwohl et al., 2020).
* **L8c, L8d score-based diffusion.** The feedforward network of L8a learns the score of the data
  distribution, and Langevin dynamics samples from it. The lab compares diffusion samples with
  stochastic attention samples on the digit data of the L7d stochastic attention lab (2026 L8b).
  Stochastic attention needs no training.
* **L9c skip-gram and GloVe.** Negative sampling is taught as a contrastive objective, which
  L14a picks up again. GloVe becomes one section of the lecture.
* **L13a transformers.** One lecture covers self-attention as modern Hopfield retrieval (L6a),
  stacked into blocks, and the GPT-style decoder that the L13b NanoGPT lab trains.

### 5.4 Labs: student work, discussion activities, and the lab check-in

**Student work (the instructor chose option A).** The 8 new labs and the reworked L3b lab give
students code to write in `src/Compute.jl`, with tests and a reference solution in
`src/Compute-solution.jl`. The reworked L1b stays a setup and system check. The 18 kept labs keep
their 2026 form: a complete walk-through stays a walk-through, and a lab with a student notebook
and a solution notebook ships both, as CHEME 5800 ships its reference solutions.

**Discussion activities.** Students sit through lab sessions without taking part, so every lab
meeting gets exactly three discussion activities, the kept labs included. Each activity is for
pairs, takes two to three minutes, and needs an answer of one or two sentences. Each activity names
the task it belongs to and the number, figure, or result it asks about. The three always come in
this order:

1. **Predict**, before a task runs. Example for L13d: "Before you run Task 2, predict which of the
   four models will forecast the final titer best."
2. **Check**, after the task runs, about one number on the screen. Example: "What final-titer
   error did your deep S4 model reach, and how does it compare with your partner's?"
3. **Explain**, at the end, out loud to a partner and then in the check-in. Example: "Tell your
   partner in one sentence why the nonlinear readout barely helped the fixed memory."

In the notebook, each activity is one short block, for example:

```
> __Discussion activity (pairs, 3 minutes):__ Before you run Task 2, predict which of the
> four models will forecast the final titer best. Write your prediction in the lab check-in.
```

**The lab check-in (the instructor chose the session code).** Each lab meeting has a Canvas quiz,
set up as a graded survey that gives full credit for submitting. The check-in asks the questions
of the three discussion activities, "Who did you work with?", and the number that the lab's last
cell prints. The check-in is open only during the lab session.

* **The session code.** Partway through the lab, the TA writes a four-digit code on the board.
  The Canvas quiz uses the session code as its access code, so a student needs the code to open
  the check-in.
* **The last cell of every lab.** A student types the session code into the last cell, which uses
  the code to pick one case (for example, one test run) and prints one number. The number comes from
  a step that gives the same answer on every laptop, such as the reference model or a lookup in the
  data. A student types the number into the check-in.
* **The credit** is for submitting. The number gives the instructor a record of which students ran
  the lab during the session; a wrong number does not change the credit. The instructor may also
  photograph the room as a second record; nothing is built for that.
* **The L1b check-in** records the result of the system check in place of the discussion
  activities.

**Files.** The Canvas text of each check-in goes in `instructor/canvas/`, as CHEME 5800 keeps its
completion surveys. No session code is stored in the repository. The instructor sets each session
code as the access code of the lab's Canvas quiz, and the instructor or a TA reads the code from
Canvas on any computer, the teaching laptop included. The lab's last cell computes the number
from the session code, so the correct number needs no file either. A short script in
`instructor/` takes the lab, its session code, and the Canvas export, and marks each student's
number as matching or not.

## 6. The late-course chain

### 6.1 One bioreactor through the last four weeks

The L13d, L14d, L15d, and L16b labs all use the fed-batch Chinese hamster ovary (CHO) cell
bioreactor simulator from CHEME 5800 L15d (`weeks/week-15/L15d/src/Bioreactor.jl` in the CHEME
5800 repository). The simulator's state holds the culture volume, the cell concentration, the
glucose and glutamine concentrations, the antibody titer, and the lactate and ammonia
concentrations. A feed policy of three numbers sets the pump: the feed rate while the pump runs,
the glucose concentration that starts the pump, and the glucose concentration that stops it.
Each run lasts 336 hours with a state saved every hour, and each assay carries 5% relative noise.

Each lab builds on the previous lab. The deep S4 design of L13d, retrained as an encoder of run
windows, becomes the encoder of the JEPA in L14d. The JEPA embedding feeds the decision heads of
L15d and the planner of L16b.

The code that the four late labs share lives in the vendored course package under `code/`, so every
weekly bundle has it. Each lab ships reference checkpoints of the models it takes from earlier labs
in its own `data/` folder. A student whose own model from an earlier lab failed can still do every
later lab.

### 6.2 L13c, L13d trained and deep S4 models

**Lecture content**

* **Where CHEME 5800 stopped.** CHEME 5800 fixed the HiPPO-LegS matrices **A** and **B** and fit
  only the output matrix **C** by ridge regression.
* **Why a learned A must be diagonal.** Diagonalizing the LegS matrix is badly conditioned: the
  entries of its eigenvector matrix grow exponentially with the state size. This is the condition
  number of CHEME 5800 L8c. The diagonal S4 model (S4D) keeps only the normal part of the LegS
  matrix, whose eigenvalues all have real part −1/2.
* **Stability by construction.** Each eigenvalue is written with real part −exp(a), so every
  learned model is stable. This is the eigenvalue test of CHEME 5800 L14a.
* **Learning the step Δ learns the time scales** of the bioreactor's fast and slow dynamics.
* **The gradient.** The output is a convolution of the input with the impulse response
  K_k = C Ā^k B̄. With a diagonal Ā, the derivatives of K_k with respect to each eigenvalue, B, and
  C fit in one line. An advanced notebook derives them.
* **Where the nonlinearity goes.** On the readout, the memory stays fixed. Between stacked
  layers, as S4 does, each layer stays linear in time, so training runs as one convolution,
  stability is still read from the eigenvalues, and the HiPPO memory still holds. Inside the
  recurrence, the model becomes the RNN of L12a and loses all three properties.
* **The RNN link.** A linear recurrence followed by a nonlinear layer can approximate any
  sufficiently regular sequence map (Orvieto et al., 2023), so the RNN line and the S4 line meet.

**Example notebook.** A deep S4 model and NanoGPT, trained ahead of time with similar parameter
counts on the Tiny Shakespeare corpus, are compared by validation loss and by samples. Students
train nothing in this notebook.

**Lab task.** Forecast a whole bioreactor run from its feed policy and pump record alone, with no
measurements in the input, and compare the four models of the two-by-two comparison on the same
test runs:

| | Linear output | Nonlinear output |
|---|---|---|
| **Fixed LegS memory** | the CHEME 5800 L15d model | a feedforward network reads the LegS state |
| **Learned memory** | learned diagonal S4 model | deep S4: stacked layers with a GELU nonlinearity between them |

**Evidence from the throwaway test (2026-12-09).** The test reproduced the 50 CHEME 5800 L15d runs
(40 training runs and 10 test runs) and scored each model by the root mean squared error of the
scaled forecast, the same score as CHEME 5800 L15d.

* In the CHEME 5800 setting, where the forecast feeds its own output back as the next input, all
  four models reach the noise floor of the one-step training loss, so training cannot tell them
  apart. The four models do not improve one after another in that setting.
* In the setting chosen for the lab, the four models separate:

  | Model | Whole-run error | Final-titer error |
  |---|---|---|
  | Fixed LegS memory, linear output | 0.227 | 59% |
  | Fixed LegS memory, nonlinear output | 0.178 | 53% |
  | Learned diagonal S4 model | 0.049 | 13% |
  | Deep S4 model | 0.0125 | 0.9% |

* The starting steps matter. Starting every step at Δ = 1, the CHEME 5800 value, the learned model
  barely moves (0.187 to 0.165). Starting the steps spread from 0.01 to 1, as S4 does, gives the
  0.049.
* Training took 3.4 minutes (nonlinear readout), 7 minutes (learned diagonal S4), and 40 minutes
  (deep S4, two layers of width 32 with 16 real states per channel, 3,000 full-batch Adam
  iterations in Float64). The deep S4 model had converged by about 1,500 iterations.
* The lab must bring each model's training under about five minutes, and the lab's training
  under about fifteen minutes in all: Float32, FFT convolution, and fewer iterations. The lab also
  ships a reference checkpoint of each model, so that a student can load a model instead of
  training it.
* Untested: a fixed memory with steps spread over many time scales, plus a nonlinear readout,
  might do much better than 0.178. That comparison belongs in the lab's "Things to try".

The throwaway scripts are in the session scratchpad and are not part of the build.

### 6.3 L14a to L14d contrastive learning and JEPA

* **L14a, L14b contrastive learning.** The InfoNCE objective, built from the negative sampling
  of L9c, and collapse, where an encoder maps every input to the same embedding. The lab learns
  embeddings of bioreactor windows: two independently noised copies of the same window form a
  positive pair, and windows from other runs give the negatives.
* **L14c, L14d JEPA.** A context encoder reads an early window of a run, and a target encoder reads
  a later window. A predictor maps the context embedding, together with the controls in between,
  to the target embedding. The encoder uses the deep S4 design of L13d, so the chain contains no
  transformer. The lecture covers the two ways to prevent collapse: a target encoder updated as
  an exponential moving average of the context encoder with a stopped gradient, and a variance
  and covariance penalty on the embeddings.

### 6.4 L15c, L15d System One: let's build our own JEV

**What JEV is.** TypeSafe AI's JEV takes a state (text or JSON) and typed questions, and in one
pass it returns probabilities instead of text:

* a **Noul** is the probability that a statement is true,
* a **Choice** is a probability for each named option, up to 255 options,
* a **Score** is a probability for each level of a scale.

TypeSafe trains JEV for calibration with a method it calls reinforcement learning for calibrated
decisions (RLCD). TypeSafe has published neither the architecture nor RLCD.

**The reverse-engineered design.** Four third-party papers (Section 11) point to one design: a
pretrained reader encodes the state once, each question reads that encoding, and small heads
score each option. The heads train directly on proper scoring rules, which reach the same optimum
as a reinforcement learning reward built from a proper scoring rule when every outcome is known.

**Lecture content**

* The instructor's JEV demonstration on bioreactor shift notes.
* The design: a frozen reader, an encoding of the state reused by every question, and decision
  heads. A Choice head scores each option against the question and applies a softmax with
  inverse temperature β, which is the modern Hopfield retrieval of L6a.
* Training on log loss plus the Brier score, recalled from L3c. Reinforcement learning is needed
  only when the model sees the outcome of the chosen option alone, the bandit setting of CHEME
  5800 L10.
* Calibration by one temperature per question type.

**Example notebook.** The CHEME 5820 NanoGPT, trained on our shift notes, is compared with the
frozen LLM. NanoGPT learns the templates and fails on new wording, because the ability to read
comes from pretraining.

**Lab tasks**

1. Fit decision heads on the bioreactor numbers, with the JEPA encoder of L14d.
2. Fit the same heads on the saved LLM hidden vectors of the shift notes.
3. Compare the calibration of the numeric model, the LLM model, and JEV's saved answers with
   reliability diagrams and the expected calibration error. An audit found that JEV 1.13, with
   probabilities rounded to two decimals, puts exactly 1.00 on one option in about three quarters
   of its answers, which gives students a question to test.

**Questions.** The state is a run's assays and feed record over its first 48 hours, plus its feed
policy. The questions
form a fixed set, each with a true answer computed from the simulator. Examples: "the
final titer will exceed X mg/L" (a Noul, with the threshold X as an input), "which nutrient runs
out first: glucose, glutamine, or neither" (a Choice), and "peak lactate on a scale from 1 to 5"
(a Score).

**Instructor-side files.** Two files ship with the lab, and the scripts that make them live in
`instructor/`:

* JEV's answers for every run and question, from the instructor's demonstration. This needs the
  instructor's JEV API access.
* The hidden vectors of a small open-weight LLM for every shift note, question, and option.

Only simulator data goes to outside services. If the JEV answer file cannot ship with the lab,
task 3 compares the numeric model and the LLM model, and the L15c lecture shows JEV's calibration
from the instructor's demonstration.

### 6.5 L16a, L16b System Two: plan with a JEPA world model

The predictor of the L14d JEPA rolls the embedding of a run forward under a candidate feed
schedule. A head decodes the final titer from the embedding, and the planner searches for the
schedule with the highest predicted titer. The lab checks each plan by running the simulator on
it. The lecture frames planning with a world model as Kahneman's System 2 and as the Mode 2 of
LeCun's JEPA paper, against the fast System One decisions of L15c.

## 7. Repository and release setup

Copy the CHEME 5800 Fall 2026 setup and change its course-specific names. The CHEME 5800
repository plan (`instructor/planning/COURSE-REPOSITORY-PLAN.md`, Section 12) asked for exactly
this reuse.

* **Layout.** Each meeting folder, `weeks/week-NN/L{n}{a-d}/`, holds its own `Include.jl`,
  notebooks, `src/`, and `data/`. Each week has a `README.md` and a `release.toml`.
* **Environment.** One `Project.toml` and `Manifest.toml` at the root, and a root `Include.jl`
  that activates them. No meeting folder carries its own environment, unlike 2026.
* **Course package.** A vendored snapshot of `VLDataScienceMachineLearningPackage` under `code/`,
  started from the CHEME 5800 Fall 2026 snapshot (it already holds the LegS and discretization
  code) and extended with the functions that the kept 2026 notebooks load.
* **Labs.** New labs and the reworked L3b lab put the student code in `src/Compute.jl` and the
  reference solution in `src/Compute-solution.jl`. Both ship in the bundle, as in CHEME 5800.
  Kept labs keep their 2026 form (Section 5.4).
* **Releases.** A pushed tag `week-NN.P` makes a GitHub Action build the bundle and open a draft
  release. From week 5 on, each week's materials are released one class meeting at a time, as in
  CHEME 5800. The scripts `scripts/build_week.py` and the root `Include.jl` hard-code CHEME 5800
  names in a dozen places, which become settings.
* **Validation.** The script `instructor/validation/week-NN/runtests.jl` runs each week's notebooks.
* **Package documentation.** A Documenter site for the course package, as in CHEME 5800.
* **Nothing that teaching needs stays on one computer.** The material is built on one computer
  and taught from a laptop that gets it with `git pull`, so everything a class meeting needs is
  committed. The two secrets stay out of git: the session codes live in Canvas (Section 5.4), and
  the JEV API key lives in an environment variable on each computer that calls JEV.
* **Agent instructions.** Copies of the CHEME 5800 `AGENTS.md` and `CLAUDE.md`, pointing to the
  shared notebook style guide.
* **Notebook names.** Each notebook is named `CHEME-5820-L{n}{x}-{Kind}-{Topic}-Spring-2027.ipynb`,
  where the kind is Lecture, Example, Advanced, Derivation, Algorithm, or Lab.

Nothing is pushed or tagged without the instructor's explicit go-ahead.

## 8. Build plan: three streams

1. **Before the term starts (about seven weeks):** the repository setup of Section 7, the week 0
   onboarding, and weeks 1 to 4, including the new L2a, L2b, L3c, and L3d meetings.
2. **January and February, in parallel with stream 3:** the late-course chain of Section 6 as
   working code, before any of its notebooks: the shared simulator setup, the S4 models trained
   in under five minutes, the contrastive and JEPA encoders, the decision heads, the LLM hidden
   vectors, the JEV answer file, and the planner.
3. **Through the semester:** every notebook written and reviewed one to two weeks before its
   release, in release order, with releases one class meeting at a time. Each lab, kept labs
   included, gets its discussion activities, its check-in cell, and its Canvas check-in text in the
   same pass.

**Dependency on the instructor.** The JEV answer file needs the instructor's JEV API access and
one demonstration run on the simulated runs before the L15d lab can be built.

## 9. Decisions

**Made by the instructor**

* One repository for lectures and labs, built like the CHEME 5800 repository.
* Reuse 2026 material as much as possible, and extend, never repeat, the CHEME 5800 topics that
  CHEME 5820 covers.
* Add JEPA and models that are not transformers.
* Extend S4 by learning **A** and **B** and adding a nonlinearity; no Mamba. A bioreactor lab plus
  a Shakespeare example, as described in Section 6.2.
* A JEV demonstration by the instructor, then "let's build our own JEV", using a real LLM and the
  CHEME 5820 NanoGPT for the text part. The LLM step stays on the instructor side.
* Shrink GloVe to a section.
* The hybrid build plan of Section 8.
* Student code to write only in the new labs and the reworked L3b lab; kept labs keep their 2026
  form.
* Simple discussion activities in every lab, and a lab check-in opened by a session code on the
  board.

**Proposed by Claude, with no objection from the instructor**

* Spectral clustering, the LDA lecture, softmax regression, and the calibration meetings in weeks
  2 and 3; diffusion in week 8; the JEM section in L7c.
* Transformers in one lecture; spiking networks moved to week 11.
* JEPA as the end point of the second half, with System One and System Two as the last two
  lecture and lab pairs.
* One bioreactor simulator for the four late labs; the JEPA encoder for the first task of the
  L15d lab; the NanoGPT comparison in an example notebook.
* Meeting READMEs that link the CHEME 5800 notebooks to read first.

**Calls made in this document**

* **The L16b decision variable is an hourly feed schedule, not the three numbers of the feed
  policy.** The JEPA predictor of L14d takes the feed record between two windows as an input, as
  the S4 emulator of L13d does. A candidate feed schedule supplies that input directly. With a
  three-number policy, the feed record depends on the state through the glucose thresholds, so
  the planner could not supply it. The simulator therefore gains a mode that follows a prescribed
  feed schedule, and the training runs of L14d include runs under random feed schedules, so that
  the planner's candidates resemble the training data.
* **The late-chain labs carry code and reference checkpoints forward, not each student's own
  models** (Section 6.1). Each model trains in under about five minutes, and each lab's training
  stays under about fifteen minutes in all.
* **The lab check-in format** of Section 5.4: exactly three discussion activities (predict, check,
  explain), a Canvas graded survey that gives credit for submitting, a last cell that turns the
  session code into one number, and the session codes kept only in Canvas.
* **The L14b contrastive lab uses bioreactor windows**, so that it shares data with L14d.
* **The L8d diffusion lab uses the digit data of the L7d stochastic attention lab (2026 L8b)**, so
  that the two samplers compare on the same data.

## 10. Left to the builder

* The datasets of the L2b and L3d labs.
* The question set, the thresholds, and the shift-note templates of L15d.
* The open-weight LLM for the hidden vectors: small, current, and licensed for teaching (for
  example SmolLM2 or a small Qwen model).
* The tuning that brings each late-chain model's training under about five minutes, and each
  lab's training under about fifteen minutes in all.
* Whether the 2026 L12d LSTM lab moves to the CHEME 5800 L15d simulator; it uses a different CHO
  model now.

## 11. Sources

**CHEME 5800 Fall 2026 repository** (`../CHEME-5800-CourseRepository-Fall-2026`): the week
READMEs and notebooks of weeks 4, 7 to 12, 14, and 15; the L15c lecture's promise to CHEME 5820;
the L16a lecture's "Next Steps"; `instructor/planning/COURSE-TOPIC-BOUNDARY-FALL-2026.md`; and
`instructor/planning/COURSE-REPOSITORY-PLAN.md`.

**CHEME 5820 Spring 2026 repositories**
(`../CHEME-5820-Instances/Spring-2026/CHEME-5820-Lectures-Spring-2026` and
`../CHEME-5820-Instances/Spring-2026/CHEME-5820-Labs-Spring-2026`).

**Papers and pages**

* Gu, Goel, and Ré (2022), S4, arXiv:2111.00396.
* Gu, Gupta, Goel, and Ré (2022), the diagonal S4 model (S4D), arXiv:2206.11893.
* Orvieto et al. (2023), universality of linear recurrences followed by nonlinear projections,
  arXiv:2307.11888.
* Grathwohl et al. (2020), JEM, "Your classifier is secretly an energy based model".
* LeCun (2022), "A Path Towards Autonomous Machine Intelligence".
* Antunes et al. (2026), Narrow Decision Models, arXiv:2610.25553.
* Agnihotri and Kapoor (2026), Calibrated Decision Rewards, arXiv:2611.25135.
* Roitman (2026), The Hitchhiker's Guide to System 1 Models, arXiv:2610.33775.
* Brom and Weigang (2026), Confidence Is Not a Promise, arXiv:2610.36311.
* TypeSafe AI documentation: https://docs.typesafe.ai/introduction
