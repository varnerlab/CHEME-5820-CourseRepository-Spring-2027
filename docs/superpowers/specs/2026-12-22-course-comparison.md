# CHEME 5820 · Spring 2027 · Current and proposed teaching materials

The current course has **28 lectures, 33 example notebooks and 28 labs**. The Sochi pit call
now opens L3c, followed by the existing digit example and check-reading lab.
Two optional F1 examples and one optional reactor lab extension remain proposed.
The [next-session plan](../plans/2026-12-22-bayesian-decisions-and-agency.md) records the
review and development order.

## The Sochi lecture and proposed extensions

| Placement | Lecture, example or lab extension | Question for students | Engineering connection |
|---|---|---|---|
| L3c | **Bayesian Decision-Making at the Pit Wall** · lecture | Would a faster sector time on intermediate tyres change your call for Norris at Sochi? | Why would the same probability lead an engineer to run one more lot? |
| After L12d | **Causal inference** · F1 example | Would the same driver have finished faster by pitting one lap earlier under the same simulated weather? | Would a different feed policy change the outcome of the same simulated batch? |
| After L15c | **Neuro-symbolic reasoning and search** · F1 example | How should we search for a feasible plan when a neural model recommends an unavailable tyre set? | Which experiment should a materials scientist run if the preferred instrument is unavailable? |
| Within L16b | **A tool-using agent** · optional extension after the existing lab tasks | Which feed schedule should the agent simulate next, and when should it stop? | Use archived polymerization batches and at most five simulator calls to select a verified plan or request review. |

The two proposed F1 examples can stand alone outside class. The agent extension could run as an instructor
demonstration if time permits. These placements introduce the four ideas with less practice than
four dedicated lecture and lab pairs would provide.

**Proposed problem set — One More Lot?** Supply the race strategy functions in the separate
assignment repository. Students reuse them to infer etch process drift, estimate how cleaning
affects wafer rejection and choose a cleaning policy that respects mandatory quality holds.

The [instructor pilot](../../../instructor/pilots/sochi_and_etch.jl)
covers the Bayesian update and the cost comparison.

## Weekly teaching plan

**[Week 0](../../../weeks/week-00/) is asynchronous.** Students set up Julia and VS Code
and run the W0a system check before class starts.

Each two-day teaching block pairs a lecture with its lab. Dates cover the course calendar,
including days off. The discussion questions connect the labs to the optional examples.

| Week | Monday and Tuesday | Wednesday and Thursday | Discussion question |
|---|---|---|---|
| [1](../../../weeks/week-01/) · Jan 25–28 | Keep L1a’s **Remember, Draw, Write** demo and the L1b setup lab. | Cluster customers and patient records with K-means. | What can a model learn without being given class labels? |
| [2](../../../weeks/week-02/) · Feb 1–4 | Use spectral clustering to separate rings and half-moons. | Use linear discriminant analysis on banknotes and patient records. | How does knowing the labels change the problem? |
| [3](../../../weeks/week-03/) · Feb 8–11 | Compare softmax and one-versus-rest digit classifiers. | Make the **Sochi pit call** using Bayes' rule. Check when a digit reader should ask a clerk for help. | When is another observation worth waiting for? |
| [4](../../../weeks/week-04/) · Feb 15–18 | February break. | Use kernel regression to predict stock growth from market data. | How does the choice of kernel change which observations matter? |
| [5](../../../weeks/week-05/) · Feb 22–25 | Classify chemical biodegradability using nearest neighbors. | Recover and classify digits with classical Hopfield networks. | How does retrieving a stored pattern differ from voting among neighbors? |
| [6](../../../weeks/week-06/) · Mar 1–4 | Connect modern Hopfield retrieval to attention and generate synthetic market data. | Sample and train a three-node Boltzmann machine in L6c/d. | How closely do the sample frequencies match the eight exact state probabilities? |
| [7](../../../weeks/week-07/) · Mar 8–11 | Study restricted Boltzmann machines and reconstruct digits in L7a/b. | Use Langevin dynamics and stochastic attention to generate digits. | Why can a restricted machine update a whole layer at once? |
| [8](../../../weeks/week-08/) · Mar 15–18 | Train a feedforward classifier on credit data. | Compare score-based diffusion with stochastic attention on digits. | What does the diffusion network learn from noisy samples? |
| [9](../../../weeks/week-09/) · Mar 22–25 | Move from counts to continuous bag of words and test chemistry analogies. | Study skip-gram and GloVe, then compare full softmax with negative sampling. | What information about a word survives in its embedding? |
| 10 · Mar 29–Apr 1 | Spring break. | Spring break. | — |
| [11](../../../weeks/week-11/) · Apr 5–8 | Recall digits from a spiking Hebbian memory. | Compress digits and modify faces with autoencoders. | Which features survive compression? |
| [12](../../../weeks/week-12/) · Apr 12–15 | Forecast thrombin generation with an Elman recurrent network. | Forecast antibody titer with a long short-term memory network. **F1 after L12d.** | How would we test whether changing the feed policy caused a higher titer? |
| [13](../../../weeks/week-13/) · Apr 19–22 | Return to L1a through transformer self-attention and NanoGPT. | Compare structured state space models (S4) with NanoGPT and forecast reactor temperatures. | How does each model use earlier observations? |
| [14](../../../weeks/week-14/) · Apr 26–29 | Learn a representation of reactor fouling with contrastive learning. | Use a joint-embedding predictive architecture (JEPA) to forecast a batch from its first 40 minutes and planned feed. | What must the model remember to predict a batch under a given feed schedule? |
| [15](../../../weeks/week-15/) · May 3–6 | Classify molecules with graph neural networks. | Read reactor shift logs and test calibration as fouling increases. **F1 after L15c.** | When must we rule out the model’s top choice? |
| [16](../../../weeks/week-16/) · May 10–11 | Plan a monomer feed with a world model and verify the plan in the simulator. **Agent extension in L16b.** | No class. | Which plan deserves the next simulator call, and when can we stop? |

### Timing the engineering problem set

Use **Weeks 13–14** as a tentative window for *One More Lot?* The assignment should include
the decision functions, a worked Bayesian update and the assumptions behind the simulated
cleaning data. Students can complete it even if they skipped the optional F1 examples.

- **Week 13.** Infer the probability of etch drift after an abnormal reading. Decide whether
  to pay for another monitor wafer and explain when the result could change the decision.
- **Week 14.** Estimate the effect of cleaning by comparing similar production runs with
  randomized cleaning decisions. Compare cleaning at fixed intervals with cleaning based on monitor
  readings. Recommend a policy using cost per lot, rejected wafers and downtime on unseen runs.

Supply both policies with mandatory quality holds enforced. Students can then finish the
assignment before the Week 15 search example. Ask them in Week 15 how a quality hold differs
from a high cost for running one more lot.

## Full semester

Each row pairs a lecture with its lab. The first meeting code identifies the lecture and the second
identifies the lab. Links open the current notebooks, including the optional example in L6b.

The [Week 0 system check](../../../weeks/week-00/README.md) precedes the first lab.
February break covers L4a/b, and Week 10 is spring break. A dash means no addition.

| Meetings | Current lecture | Current examples | Current lab | Proposed addition |
|---|---|---|---|---|
| L1a/b | [What can a machine learn?](../../../weeks/week-01/L1a/CHEME-5820-L1a-Lecture-CourseIntroduction-Spring-2027.ipynb) | [Remember, Draw, Write and transformer self-attention](../../../weeks/week-01/L1a/CHEME-5820-L1a-Example-OneEquation-Spring-2027.ipynb) | [Setup and system check](../../../weeks/week-01/L1b/CHEME-5820-L1b-Lab-SetupAndSystemCheck-Spring-2027.ipynb) | — |
| L1c/d | [K-means clustering](../../../weeks/week-01/L1c/CHEME-5820-L1c-Lecture-KMeans-Spring-2027.ipynb) | [Customer spending](../../../weeks/week-01/L1c/CHEME-5820-L1c-Example-KMeansCustomerSpending-Spring-2027.ipynb) | [Cluster heart failure records](../../../weeks/week-01/L1d/CHEME-5820-L1d-Lab-KMeansHeartFailure-Spring-2027.ipynb) | — |
| L2a/b | [Spectral clustering](../../../weeks/week-02/L2a/CHEME-5820-L2a-Lecture-SpectralClustering-Spring-2027.ipynb) | [Customer spending graphs](../../../weeks/week-02/L2a/CHEME-5820-L2a-Example-SpectralClusteringCustomers-Spring-2027.ipynb) | [Separate rings and half-moons](../../../weeks/week-02/L2b/CHEME-5820-L2b-Lab-SpectralClustering-Spring-2027.ipynb) | — |
| L2c/d | [Linear discriminant analysis](../../../weeks/week-02/L2c/CHEME-5820-L2c-Lecture-LinearDiscriminantAnalysis-Spring-2027.ipynb) | [Genuine and forged banknotes](../../../weeks/week-02/L2c/CHEME-5820-L2c-Example-BanknoteLDA-Spring-2027.ipynb) | [Classify heart failure records](../../../weeks/week-02/L2d/CHEME-5820-L2d-Lab-LDAHeartFailure-Spring-2027.ipynb) | — |
| L3a/b | [Softmax regression](../../../weeks/week-03/L3a/CHEME-5820-L3a-Lecture-SoftmaxRegression-Spring-2027.ipynb) | [Handwritten digits](../../../weeks/week-03/L3a/CHEME-5820-L3a-Example-SoftmaxDigits-Spring-2027.ipynb) | [Compare softmax with one-versus-rest](../../../weeks/week-03/L3b/CHEME-5820-L3b-Lab-SoftmaxVersusOneVersusRest-Spring-2027.ipynb) | — |
| L3c/d | [Bayesian Decision-Making at the Pit Wall](../../../weeks/week-03/L3c/CHEME-5820-L3c-Lecture-CalibrationAndDecisions-Spring-2027.ipynb) | [An overconfident digit reader](../../../weeks/week-03/L3c/CHEME-5820-L3c-Example-OverconfidentDigits-Spring-2027.ipynb) | [Route uncertain digits to a clerk](../../../weeks/week-03/L3d/CHEME-5820-L3d-Lab-CalibratedCheckReading-Spring-2027.ipynb) | — |
| L4c/d | [Kernel functions and regression](../../../weeks/week-04/L4c/CHEME-5820-L4c-Lecture-KernelFunctions-Spring-2027.ipynb) | [Rank firms with covariance and kernel matrices](../../../weeks/week-04/L4c/CHEME-5820-L4c-Example-FirmSimilarityScores-Spring-2027.ipynb) | [Predict UPS growth from market data](../../../weeks/week-04/L4d/CHEME-5820-L4d-Lab-KernelRegression-Spring-2027.ipynb) | — |
| L5a/b | [K-nearest neighbors](../../../weeks/week-05/L5a/CHEME-5820-L5a-Lecture-KNNClassification-Spring-2027.ipynb) | [Kernel similarities on concentric rings](../../../weeks/week-05/L5a/CHEME-5820-L5a-Example-KernelizedKNN-Spring-2027.ipynb) | [Classify chemical biodegradability](../../../weeks/week-05/L5b/CHEME-5820-L5b-Lab-KNNBiodegradation-Spring-2027.ipynb) | — |
| L5c/d | [Classical Hopfield networks](../../../weeks/week-05/L5c/CHEME-5820-L5c-Lecture-ClassicalHopfieldNetworks-Spring-2027.ipynb) | [Recover binary images](../../../weeks/week-05/L5c/CHEME-5820-L5c-Example-ClassicalHopfieldNetworks-Spring-2027.ipynb) | [Classify handwritten digits](../../../weeks/week-05/L5d/CHEME-5820-L5d-Lab-HopfieldClassifier-Spring-2027.ipynb) | — |
| L6a/b | [Modern Hopfield networks and attention](../../../weeks/week-06/L6a/CHEME-5820-L6a-Lecture-ModernHopfieldNetworks-Spring-2027.ipynb) | [Retrieve grayscale faces](../../../weeks/week-06/L6a/CHEME-5820-L6a-Example-ModernHopfieldNetwork-Spring-2027.ipynb) · [Diagnose synthetic market data (L6b)](../../../weeks/week-06/L6b/CHEME-5820-L6b-Example-SyntheticMarketData-Spring-2027.ipynb) | [Generate synthetic market days](../../../weeks/week-06/L6b/CHEME-5820-L6b-Lab-HopfieldMarketGenerator-Spring-2027.ipynb) | — |
| L6c/d | [Boltzmann machines](../../../weeks/week-06/L6c/CHEME-5820-L6c-Lecture-BoltzmannMachines-Spring-2027.ipynb) | [Sample a three-node machine](../../../weeks/week-06/L6c/CHEME-5820-L6c-Example-SmallBoltzmannMachine-Spring-2027.ipynb) | [Compare Gibbs samples with exact probabilities and train the machine](../../../weeks/week-06/L6d/CHEME-5820-L6d-Lab-SmallBoltzmannMachine-Spring-2027.ipynb) | — |
| L7a/b | [Restricted Boltzmann machines](../../../weeks/week-07/L7a/CHEME-5820-L7a-Lecture-RestrictedBoltzmannMachines-Spring-2027.ipynb) | [Train a full Boltzmann machine by exact gradient ascent](../../../weeks/week-07/L7a/CHEME-5820-L7a-Example-TrainingSmallBoltzmannMachine-Spring-2027.ipynb) | [Reconstruct digits with a trained restricted machine](../../../weeks/week-07/L7b/CHEME-5820-L7b-Lab-RBMContrastiveDivergence-Spring-2027.ipynb) | — |
| L7c/d | [Langevin dynamics and stochastic attention](../../../weeks/week-07/L7c/CHEME-5820-L7c-Lecture-EnergyMethods-Spring-2027.ipynb) | [Sample digits from a classifier](../../../weeks/week-07/L7c/CHEME-5820-L7c-Example-JointEnergyModelDigits-Spring-2027.ipynb) · [Explore stochastic attention on digits](../../../weeks/week-07/L7c/CHEME-5820-L7c-Example-StochasticAttentionDigits-Spring-2027.ipynb) | [Retrieve and generate digits at different temperatures](../../../weeks/week-07/L7d/CHEME-5820-L7d-Lab-StochasticAttention-Spring-2027.ipynb) | — |
| L8a/b | [Feedforward networks](../../../weeks/week-08/L8a/CHEME-5820-L8a-Lecture-FeedforwardNetworks-Spring-2027.ipynb) | [Classify digits](../../../weeks/week-08/L8a/CHEME-5820-L8a-Example-FeedforwardDigits-Spring-2027.ipynb) | [Classify consumer credit scores](../../../weeks/week-08/L8b/CHEME-5820-L8b-Lab-CreditRiskNetwork-Spring-2027.ipynb) | — |
| L8c/d | [Score-based diffusion](../../../weeks/week-08/L8c/CHEME-5820-L8c-Lecture-ScoreBasedDiffusion-Spring-2027.ipynb) | [A Gaussian mixture](../../../weeks/week-08/L8c/CHEME-5820-L8c-Example-DiffusionGaussianMixture-Spring-2027.ipynb) | [Compare diffusion and stochastic attention on digits](../../../weeks/week-08/L8d/CHEME-5820-L8d-Lab-DiffusionVersusStochasticAttention-Spring-2027.ipynb) | — |
| L9a/b | [Bag of words and continuous bag of words (CBOW)](../../../weeks/week-09/L9a/CHEME-5820-L9a-Lecture-BagOfWordsAndCBOW-Spring-2027.ipynb) | [Count-based text features](../../../weeks/week-09/L9a/CHEME-5820-L9a-Example-BagOfWords-Spring-2027.ipynb) · [Learn CBOW embeddings](../../../weeks/week-09/L9a/CHEME-5820-L9a-Example-CBOW-Spring-2027.ipynb) | [Solve chemistry word analogies](../../../weeks/week-09/L9b/CHEME-5820-L9b-Lab-CBOWAnalogies-Spring-2027.ipynb) | — |
| L9c/d | [Skip-gram, negative sampling and GloVe](../../../weeks/week-09/L9c/CHEME-5820-L9c-Lecture-SkipGramAndGloVe-Spring-2027.ipynb) | [Train GloVe](../../../weeks/week-09/L9c/CHEME-5820-L9c-Example-GloVe-Spring-2027.ipynb) · [Train skip-gram](../../../weeks/week-09/L9c/CHEME-5820-L9c-Example-SkipGram-Spring-2027.ipynb) | [Compare full softmax and negative sampling on a chemistry corpus](../../../weeks/week-09/L9d/CHEME-5820-L9d-Lab-SkipGram-Spring-2027.ipynb) | — |
| L11a/b | [Spiking neural networks](../../../weeks/week-11/L11a/CHEME-5820-L11a-Lecture-SpikingNeuralNetworks-Spring-2027.ipynb) | [Hebbian associative memory](../../../weeks/week-11/L11a/CHEME-5820-L11a-Example-SpikingNeuralNetwork-Spring-2027.ipynb) | [Recall digits from spike trains](../../../weeks/week-11/L11b/CHEME-5820-L11b-Lab-SpikingHebbianMemory-Spring-2027.ipynb) | — |
| L11c/d | [Autoencoders](../../../weeks/week-11/L11c/CHEME-5820-L11c-Lecture-Autoencoders-Spring-2027.ipynb) | [Compress and reconstruct digits](../../../weeks/week-11/L11c/CHEME-5820-L11c-Example-AutoencoderDigits-Spring-2027.ipynb) | [Modify faces using arithmetic on learned codes](../../../weeks/week-11/L11d/CHEME-5820-L11d-Lab-FaceAutoencoder-Spring-2027.ipynb) | — |
| L12a/b | [Recurrent neural networks (RNNs)](../../../weeks/week-12/L12a/CHEME-5820-L12a-Lecture-RecurrentNeuralNetworks-Spring-2027.ipynb) | [Forecast thrombin generation](../../../weeks/week-12/L12a/CHEME-5820-L12a-Example-RNNTimeSeries-Spring-2027.ipynb) | [Predict thrombin curves in hemophilia A with an Elman RNN](../../../weeks/week-12/L12b/CHEME-5820-L12b-Lab-ThrombinRNN-Spring-2027.ipynb) | — |
| L12c/d | [Long short-term memory (LSTM) networks](../../../weeks/week-12/L12c/CHEME-5820-L12c-Lecture-LSTM-Spring-2027.ipynb) | [Forecast a fed-batch bioreactor](../../../weeks/week-12/L12c/CHEME-5820-L12c-Example-LSTMBioreactor-Spring-2027.ipynb) | [Predict final antibody titer under different feed policies](../../../weeks/week-12/L12d/CHEME-5820-L12d-Lab-LSTMBioreactor-Spring-2027.ipynb) | **After L12d** · Causal F1 example |
| L13a/b | [Transformers](../../../weeks/week-13/L13a/CHEME-5820-L13a-Lecture-Transformers-Spring-2027.ipynb) | [Classify review sentiment](../../../weeks/week-13/L13a/CHEME-5820-L13a-Example-AttentionSentiment-Spring-2027.ipynb) · [Train NanoGPT on Shakespeare](../../../weeks/week-13/L13a/CHEME-5820-L13a-Example-NanoGPTShakespeare-Spring-2027.ipynb) | [Compare decoding methods and inspect attention](../../../weeks/week-13/L13b/CHEME-5820-L13b-Lab-NanoGPT-Spring-2027.ipynb) | — |
| L13c/d | [Structured state space models (S4)](../../../weeks/week-13/L13c/CHEME-5820-L13c-Lecture-StructuredStateSpaceModels-Spring-2027.ipynb) | [Compare S4 with NanoGPT](../../../weeks/week-13/L13c/CHEME-5820-L13c-Example-S4LanguageModel-Spring-2027.ipynb) | [Compare four reactor temperature forecasts](../../../weeks/week-13/L13d/CHEME-5820-L13d-Lab-ReactorForecasts-Spring-2027.ipynb) | — |
| L14a/b | [Contrastive learning](../../../weeks/week-14/L14a/CHEME-5820-L14a-Lecture-ContrastiveLearning-Spring-2027.ipynb) | [Learn from unlabeled digits](../../../weeks/week-14/L14a/CHEME-5820-L14a-Example-DigitsWithoutLabels-Spring-2027.ipynb) | [Detect reactor fouling from sensor data](../../../weeks/week-14/L14b/CHEME-5820-L14b-Lab-ContrastiveReactor-Spring-2027.ipynb) | — |
| L14c/d | [Joint-embedding predictive architectures (JEPA)](../../../weeks/week-14/L14c/CHEME-5820-L14c-Lecture-JointEmbeddingPrediction-Spring-2027.ipynb) | [A heated tank with broken sensors](../../../weeks/week-14/L14c/CHEME-5820-L14c-Example-HeatedTankJEPA-Spring-2027.ipynb) | [Forecast a batch from its first 40 minutes and planned feed](../../../weeks/week-14/L14d/CHEME-5820-L14d-Lab-ReactorJEPA-Spring-2027.ipynb) | — |
| L15a/b | [Graph neural networks](../../../weeks/week-15/L15a/CHEME-5820-L15a-Lecture-GraphNeuralNetworks-Spring-2027.ipynb) | [Zachary’s Karate Club](../../../weeks/week-15/L15a/CHEME-5820-L15a-Example-GraphNeuralNetworks-Spring-2027.ipynb) | [Classify MUTAG molecules](../../../weeks/week-15/L15b/CHEME-5820-L15b-Lab-MUTAGGraphNetwork-Spring-2027.ipynb) | — |
| L15c/d | [System One — calibrated decisions](../../../weeks/week-15/L15c/CHEME-5820-L15c-Lecture-DecisionModels-Spring-2027.ipynb) | [Read a reactor shift log](../../../weeks/week-15/L15c/CHEME-5820-L15c-Example-ShiftLogDecisions-Spring-2027.ipynb) | [Test calibration as the reactor wall fouls](../../../weeks/week-15/L15d/CHEME-5820-L15d-Lab-BatchDecisions-Spring-2027.ipynb) | **After L15c** · F1 strategy search |
| L16a/b | [System Two — planning with a world model](../../../weeks/week-16/L16a/CHEME-5820-L16a-Lecture-PlanningWithWorldModels-Spring-2027.ipynb) | [Plan tank heating](../../../weeks/week-16/L16a/CHEME-5820-L16a-Example-PlanTankTemperature-Spring-2027.ipynb) | [Choose a monomer feed schedule and check it in the simulator](../../../weeks/week-16/L16b/CHEME-5820-L16b-Lab-FeedPlanning-Spring-2027.ipynb) | **In L16b** · Reactor agent extension |

## What the earlier draft would have changed

The [earlier discussion draft](2026-12-22-reasoning-and-agency-proposal.md#where-the-four-pairs-fit)
made room for four new lecture and lab pairs. The table below identifies the tradeoffs in that draft.
The proposal above keeps each of these meetings intact.

| Current meetings | Earlier proposal | What students would have lost or taken elsewhere |
|---|---|---|
| L6c/d and L7a/b | Teach the Bayesian F1 case in L6c/d and combine both Boltzmann lectures in L7a. | Students would keep the three-node example but lose the standalone sampling and training lab. |
| L9a/b and L9c/d | Combine word embeddings in L9a/b and move autoencoders into L9c/d. | The analogy exercise and full GloVe treatment would become optional. |
| L11a/b and L11c/d | Teach F1 causal inference and constrained search in Week 11. | Spiking networks would become optional. The face autoencoder lab would move to Week 9. |
| L12a/b and L12c/d | Combine the Elman RNN and LSTM on one forecasting task and move graph networks into L12c/d. | Students would lose separate thrombin and bioreactor forecasting labs. |
| L15a/b, L15c/d and L16a/b | Move both reactor decision and planning pairs to Week 15 and give Week 16 to the agent. | Graph networks would move to Week 12. Students would have a full agent lab in place of the optional extension. |
