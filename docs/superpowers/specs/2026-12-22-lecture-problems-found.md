# Lecture problems found while building the slide decks

December 22, 2026. The decks avoid these statements or use a narrower one. Only the L15c calibration
problem has been fixed in the notebooks.

**Checked** means that Claude confirmed the problem in the notebook, with a calculation, or by running
the example. **Reported** means that Codex or a helper agent reported the problem, and nobody has
confirmed it since.

## Results that change what a lecture says

1. **L15c, calibration table (fixed December 22, 2026).** The Choice row said that calibration on familiar
   wording cut the log loss from 0.31 to 0.15. The head gets every calibration entry right, and its loss
   rounded to exactly zero at β = 6.77, where `fit_inverse_temperature(...)` stopped. The function now computes
   the loss from the scores, and picks its largest value, β = 20. The test loss is 0.32. Both notebooks, the
   deck, and the week 15 tests have the new result. The results of the L15d lab, which uses the same function,
   did not change.
2. **L12c, LSTM example (checked).** The predicted final titers of the ten test runs are off by 29% on
   average. Two runs are off by 85% and 93% (471 against 3,209 mg/L, and 219 against 3,128 mg/L). The
   text around the table does not mention these two runs. Predicting the average training run for every
   test run gives an error of 0.8%, so the LSTM is worse than that constant. The error is the same on the
   40 training runs (31% on average), so the trouble is the rollout, not the unseen feed policies. Fed the
   true states, the model predicts the next hour well: its MSE is 0.00004, against 0.040 for the rollout.
3. **L12c, simulation notebook (checked).** Three conclusions are contradicted by the notebook's own sweeps.
   (a) "A higher Y_X/glc ... also increases antibody secretion": the titers of the sweep are 2,354, 3,232,
   and 2,448 mg/L, so the highest yield gives less than the middle one. At Y_X/glc = 0.12 glutamine runs
   out with 11 mM glucose left, and the feed never fires. (b) "Cells with lower inhibition constants show
   earlier growth arrest": biomass peaks at hour 225, 198, and 214 for K_I_lac, and at 229, 185, and 209
   for K_I_amm, so the most sensitive cells peak last. The rest of that sentence, about higher peak biomass
   and titer, holds. (c) The Warburg explanations say that high glucose drives lactate. The lactate yield
   is a constant, so lactate follows glucose uptake, which growth sets.
4. **L12c, simulation notebook (checked).** Four different parameter sets are called the baseline. Task 1
   uses F_max = 0.01 L/h with a 1 to 5 mM band; every sweep uses 0.10 L/h with a 2 to 20 mM band. The sweeps
   label mu_max = 0.035, K_I_amm = 8.0, and Y_lac_glc = 1.2 as baseline, while `build_default_parameters(...)`
   uses 0.029, 6.5, and 1.23. The middle curve of the mu_max sweep reaches 3,435 mg/L, and the Baseline row
   of the scenario table reaches 3,232 mg/L.
5. **L12c, simulation notebook (checked).** The Task 1 baseline feed fires on a knife edge. Before the feed,
   glucose minus three times glutamine is conserved at 25 - 3(8) = 1 mM, so glucose cannot fall below the
   1 mM threshold that `Glc_min` sets. Glucose reaches exactly 1.00000000 mM as glutamine reaches zero.
   Julia fires the feed there, at hour 133 or 134 depending on the tolerance; Codex's own integration never
   fired it and ended at 2,244 mg/L against Julia's 3,003 mg/L.
6. **L6a, example (checked).** The example ships with β = 0.01 and recovered the target image in 0 of 5
   trials. It recovered 4 of 5 at β = 20, and 5 of 5 at β = 100.
7. **L6a, lecture (checked).** The lecture gives 1 to 5 iterations in one place and 10 to 100 in another.
   "Try reducing β" for slow convergence looks backwards on the example's images: the median was 15
   iterations at β = 5, and 3 at β = 50. The theorem gives no exponential rate, although the lecture says
   that it does. The objectives and the summary promise a link to attention that no section shows.
8. **L8c (checked).** The ratio of the score step to the noise step is not the same at every noise level.
   In the lecture's own example it is 0.286 at σ = 3 and 0.052 at σ = 0.05.
9. **L16a (checked).** "A single plan loses more than 13 °C": the temperature drops 12.6 °C, and ends
   13.6 °C below the target. The lecture also says that a planner with H = 1 overshoots. With a perfect
   model of this tank, that planner peaks at 55.02 °C for a target of 55 °C.
10. **L2c (checked).** The SVD route that the lecture recommends for a singular within-class scatter matrix
   does not solve the eigenproblem in that case (relative residual 0.62 in one test).
11. **L6c (checked).** The text updates every node from "the previous turn". Updating all nodes at once
   samples a different distribution. The package updates the nodes one at a time, which is correct.
12. **L7a (checked).** The CD-k update uses v_i p_j. For units with values of ±1 it needs v_i (2p_j − 1).

## Statements to correct

- **L1a and L3c (checked).** L1a says twice that the course ends with a plan for a bioreactor, and
  L3c says that week 15 answers questions about bioreactor runs. Weeks 15 and 16 use a polymerization
  reactor.
- **L1a example (reported).** "At β = 40, each drawing is a copy of one stored image": true for 3 of 80.
- **L1c (checked).** The mini-batch cost is O(BKm), not O(Bm).
- **L1c (reported).** The empty-cluster rule and the stopping rule differ from the code. The silhouette
  score uses squared distances. The features are not scaled, although the lecture says to scale them.
- **L2a (reported).** σ is described as the distance where two points stop being alike. "The gap shrinks"
  is not always true.
- **L3a (checked).** The inner sum is the negative of the cross-entropy.
- **L3a (reported).** `learn(...)` continues from the stored weights, and `build(...)` sets them to zero.
- **L3c (reported).** Calibrated confidence is not enough for the expected cost to match the average cost.
- **L4c (checked).** The weights α come from training, and do not depend on the query point. The data
  cover 2014 to 2024, not 10 years.
- **L4c (reported).** The kernel matrix uses raw inputs, but the prediction uses augmented inputs.
- **L5a (checked).** The lecture promises a comparison of distance-based and kernelized KNN. With an RBF
  kernel and equal votes, both methods choose the same neighbors. Also, K = 1 does rule out ties.
- **L5c (checked).** "Short oscillation cycles" contradicts the lecture's own convergence theorem. A short
  patience does not show convergence: with a patience of 5, none of 40 runs had reached a fixed point.
- **L5c (reported).** Retrieval does not always give the closest memory. The 0.138N limit assumes random
  patterns.
- **L7a (reported).** "Maximizing the second term (the cross-entropy)" has the wrong sign.
- **L7c, advanced notebook (checked).** The softmax covariance norm bound of 1/4 should be 1/2. The final
  condition on β is correct.
- **L7c (reported).** One figure says that the noise is scaled by 1/β, and the labels of the β figure
  conflict.
- **L8a (reported).** Backpropagation is called gradient descent. Universal approximation has no conditions.
- **L9a (reported).** The control-token IDs do not fit the one-hot length. "Most entries are zero" when
  three of seven are.
- **L9c (reported).** The shapes in the PMI formula do not match, and the formula needs a different noise
  distribution.
- **L11a (checked).** Without the refractory guard, a neuron fires on every step only for an input near 22
  times the threshold, not for any input above the threshold.
- **L11a (reported).** IBM NorthPole is listed as a chip that communicates with spikes. IBM describes it as
  a digital inference chip.
- **L11a example (reported).** Recall at p = 1 is 0.33, not zero. The spread shrinks in overload.
- **L11c (checked).** "It converges to the same solution" as PCA should say the same subspace, as the rest
  of the lecture does.
- **L12a example (checked).** The text says that the output is linear, but `src/ElmanRNN.jl` applies a sigmoid.
- **L12a derivation (checked).** Norms above one do not force the product to grow. The matrix [0 2; 0 0] has
  a norm of 2, and its square is zero.
- **L12a (reported).** The growth claim for |λ| > 1 holds only for the identity activation. The conversion to nM
  uses the minimum and maximum of each test curve.
- **L12c lecture (checked).** The candidate is counted as a gate ("4 gates", "3 gates"), two sentences after
  the text correctly names three. The GRU sentence "the update gate controls how much of the previous hidden
  state to retain" is backwards for the equation above it, where z writes the candidate and 1 - z retains.
- **L12c lecture (checked).** "The cell state provides an unimpeded path" and "gradients flow backward with
  minimal decay" need the forget gate near one: a constant 0.9 leaves 2.7e-5 of the gradient after 100 steps.
  The deck states the condition. The spectral radius bullet treats a product of time-varying Jacobians as the
  powers of one matrix, which Gelfand's formula does not cover; the norm sentence after it is right.
  "Dependencies that Elman RNNs cannot capture" is about what is learnable, not what is representable.
- **L12c example (checked).** The saved model has 487 epochs, and the notebook sets 500. On a normal run the
  notebook loads that checkpoint and never trains, although the text says that we train the model and that the
  loss plot verifies convergence. The reported best loss, 5.189e-5, is an average over an epoch in which the
  weights kept changing, not the loss of the saved model. The checkpoint stores no split or bounds, so it still
  loads after a student changes `train_fraction`, and the test runs are then no longer held out.
- **L12c example (checked).** The figure of the 50 antibody curves is built but never displayed: cell 9 ends
  with a bare `p` before the tuple. The text after it describes curves the student cannot see.
- **L12c example (checked).** Normalized lactate and ammonia are the same curve to 1e-15, because both rates
  are proportional to growth and both dilute alike. Two of the seven predicted states carry one signal.
- **L12c example (checked).** The per-run MSE includes the initial state, which the model copies rather than
  predicts, so every run starts with an exact value. `grad_clip` is called a maximum gradient norm, but
  `ClipGrad` limits each component: it maps [3, 4] to [1, 1].
- **L12c code (checked).** `src/Parameters.jl` credits "the Hockin-Mann CHO fed-batch model literature". The
  Hockin and Mann model is a blood coagulation model, and the file's own comments cite Xing et al. (2010).
  `Y_P_glc` and `Y_P_gln` are documented parameters that nothing uses. The default `u0` and time span of
  `simulate_fedbatch(...)` never fire the feed, because they put the glucose floor at 13 mM; both notebooks
  pass their own. The figure `figs/lstm_cell.svg` has the alt text "General Tree Example".
- **L13a (checked).** The 1.1-million-character file is not the complete works of Shakespeare. The limit
  `N_MAX = 32` cuts 244 of the 999 reviews. Of the 7 reviews with "worst enemy", 4 lose those words.
- **L13a (reported).** In the block figure, P is added, but the next step reads LayerNorm(X).
- **L13c (checked).** "The hidden state determines the output" leaves out the current input, which enters the
  output equation through D u.
- **L14a (reported).** One step of the gradient derivation says "take the logarithm of the softmax", but the
  expression is the negative logarithm.
- **L14c (reported).** A constant encoder gives a prediction loss of zero only if the predictor also returns
  that constant. The comparison table says that an autoencoder can generate new inputs, but this autoencoder is
  trained only to reconstruct its inputs.
- **L15a (checked).** An LSTM is listed as a permutation-invariant aggregator, but its output depends on the
  order of the neighbors.
- **L15a (reported).** With many layers the node vectors become parallel, not equal. The 97% separation holds for one
  seed (median 88% over 300 seeds).
- **L15c (reported).** TypeSafe now lists a fourth question type. The Hopfield comparison ignores b_k.
- **L16a (reported).** "A real plant needs all three" has no support in the lecture.
- **Lecture numbers (checked).** Twelve lectures name another meeting by number: L3c, L4c, L7a, L7c, L8c,
  L9c, L11a, L11c, L12a, L12c, L13a, and L15a.

## Figures

- **L6a:** the notebook still links the old PNG that is marked "NeedToRedrawThis". The new figure is in
  `weeks/week-06/L6a/figs/Fig-Memory-Mix/`.
- **Small labels on a projector:** L3c reliability diagram, L4c kernel sum, L5c (both figures), L6c, L7a,
  L7c, L8a, L9a, L9c GloVe pipeline, L12c LSTM cell, L13a block, L15a schematic.
- **Slides where a new figure could replace text:** L1a 16; L1c 14, 20; L2a 20; L2c 16, 22; L3a 9, 23;
  L3c 21; L5a 16; L5c 20; L6c 11; L7a 16, 17; L7c 13; L8c 16; L9a 14; L11c 10; L12c 5, 10; L13a 20;
  L13c 13, 14; L14a 4, 5; L14c 21; L15a 23; L15c 18; L16a 13, 16.

## Slides edited after the second Codex pass

Codex has not read these final versions.

L1a 7, 14, 16, 18; L1c 15, 17; L2a 5, 16, 18, 21, 22; L2c 20, 23; L3a 9, 18; L3c 9, 15, 17, 22; L4c 10, 11,
17; L5a 8 to 11, 15, 16; L5c 10, 14, 19, 22; L6a 5, 11, 12; L6c 2, 20; L7a 4, 11; L7c 14, 15, 18; L8a 10, 16;
L8c 4, 7, 11, 15, 16, 20, 22; L9a 1, 12, 17; L9c 13, 16, 17, 20, 21; L11a 4, 8, 9, 14, 17, 22; L11c 5, 9, 20;
L12a 12, 17, 20; L12c 13; L13a 7, 12, 14, 16, 21, 25; L13c 20; L14a 2, 8, 12, 16; L14c 14, 20, 21; L15a about
ten slides; L15c 10, 16, 17, 19, 20; L16a 5, 7, 12.
