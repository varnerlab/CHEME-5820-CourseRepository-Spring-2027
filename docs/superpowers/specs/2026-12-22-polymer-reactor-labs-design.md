# The late labs move to the Chylla–Haase polymerization reactor

Date: 2026-12-22. Status: proposed, awaiting the instructor's go-ahead.

## Why

The five labs of weeks 13 to 16 (L13d, L14b, L14d, L15d, L16b) were designed around the
fed-batch cell-culture simulator in `code/src/FedBatchBioreactor.jl`. The instructor has asked
for a process that is not biological. Two problems made the change easy to accept:

- The cell-culture runs under feed policies barely differ in outcome. Over 400 runs the final
  titer spans 2447 to 2821 mg/L, 393 of the 400 clear 2500 mg/L, and every run crosses
  2000 mg/L between hour 240 and hour 288. The decision questions of L15d had almost no
  spread to work with.
- The labs need a hidden operating state that a model can learn to infer. The cell-culture
  runs carry only the three policy numbers.

## The replacement

The labs use the Chylla–Haase semi-batch polymerization reactor, an industrial temperature
control benchmark. The reactor is a stirred tank of about 30 gallons with a cooling jacket and
a coolant recirculation loop. The operator heats the reactor to a setpoint, feeds monomer over
two intervals, and must hold the reactor temperature within 0.6 K of the setpoint while the
reaction releases heat.

### Sources

- R. W. Chylla and D. R. Haase, "Temperature control of semibatch polymerization reactors,"
  Computers and Chemical Engineering 17(3):257–264, 1993, with the corrigendum in the same
  volume, 17(12):1213.
- K. Graichen, V. Hagenmeyer, and M. Zeitz, "Adaptive feedforward control with parameter
  estimation for the Chylla–Haase polymerization reactor," Proceedings of the 44th IEEE
  Conference on Decision and Control and the European Control Conference, Seville, 2005,
  pages 3049–3054. This paper gives the corrected reference model, equations 1 to 5, and the
  0.2 kW m⁻² K⁻¹ floor on the overall heat transfer coefficient.
- D. Vasanthi, B. Pranavamoorthy, and N. Pappa, "Online estimation and adaptive temperature
  control of polymerization reactor," Preprints of the 10th IFAC Symposium on Dynamics and
  Control of Process Systems, Mumbai, 2013, pages 300–306. Tables I to IV of this paper print
  the empirical relations for the polymerization rate, the jacket heat transfer area, and the
  overall heat transfer coefficient, with the parameter values for polymer B.
- M. M. Nabi, "Neural model-based advanced control of Chylla–Haase reactor," PhD thesis,
  Liverpool John Moores University. Tables 3.1 to 3.3 of this thesis print the same model with
  the parameter values for both polymer A and polymer B, including the reactor geometry that
  the two papers leave out.

### The model

Five states: the monomer mass, the polymer mass, the reactor temperature, and the outlet and
inlet temperatures of the coolant. The polymerization rate is first order in monomer mass, with
an Arrhenius constant and a factor in the batch viscosity. The viscosity rises with the solid
mass fraction and falls with temperature. The jacket heat transfer area grows as the batch fills
the reactor. The overall heat transfer coefficient falls as the batch thickens, and a fouling
term lowers it further from batch to batch. The coolant loop carries two transport delays, and a
split-range valve either injects ice water or steam.

Four disturbances give the run-to-run variation the labs need. The impurity factor multiplies
the reaction rate and takes a value between 0.8 and 1.2, fixed within a batch and drawn fresh
for each one. The fouling factor takes one of five values, one per batch since the last cleaning.
The ambient and coolant inlet temperatures differ between winter and summer. The two transport
delays vary by a quarter of their nominal values.

### What a run shows and what it hides

The plant measures the reactor temperature, the two coolant temperatures, the valve position,
and the monomer feed rate. It does not measure the monomer and polymer masses, the conversion,
the batch viscosity, the overall heat transfer coefficient, the reaction heat, the impurity
factor, or the fouling state. The benchmark papers estimate the reaction heat and the heat
transfer coefficient with a Kalman filter, so the course's own task is the published one.

### Implementation check

A prototype of the model in Julia, with a step of 0.5 s and ring buffers for the two transport
delays, reproduces the published behavior:

- The overall heat transfer coefficient starts at 0.75 kW m⁻² K⁻¹ in the first batch and at
  0.49 kW m⁻² K⁻¹ in the fifth, and falls to the 0.2 kW m⁻² K⁻¹ floor by the end of the batch,
  which is the behavior Graichen and colleagues report for polymer B.
- The recipe's two feed intervals deliver 36.3 kg of monomer, which with the 11.0 kg precharge
  gives 47.3 kg of polymer, and a batch volume near 93 L in a reactor of about 114 L.
- The peak reaction heat is near 4.9 kW.
- A quickly tuned cascade of two proportional-integral controllers holds the reactor
  temperature within 1.26 K of the setpoint, which is the order of the published cascade
  results. The controller is not tuned, so this is a plausibility check, not a validation
  against the papers' figures.
- Holding the valve at full steam drives the reactor to 440 K, so the safety limit that the
  planner must respect is reachable.

## The five labs

- **L13d.** Four emulators forecast the reactor temperature over a batch from the control
  record alone. The two-by-two comparison of fixed against learned memory, and linear against
  nonlinear readout, carries over unchanged from the design the instructor approved.
- **L14b.** Contrastive learning on 30-minute windows of the measured signals. A positive pair
  is two noisy copies of one window. A linear probe then recovers the fouling state and the
  impurity factor, neither of which the plant measures.
- **L14d.** A joint embedding predictive model. The context is the first 40 minutes of
  measurements. The predictor rolls the embedding forward under the planned valve position and
  feed rate, and a readout reports the reaction heat and the conversion.
- **L15d.** Typed decision questions with per-question heads: whether the batch holds the 0.6 K
  tolerance through the feed, what the operator should change, and a band for the peak
  temperature deviation. Training on the first three batches since cleaning and testing on the
  fifth gives a real distribution shift to calibrate against.
- **L16b.** Plan the monomer feed schedule with the learned model, to consume the monomer as
  fast as possible while holding the tolerance, then check the plan on the simulator. A planner
  that trusts its model proposes a feed that overshoots the limit in the simulator.

## Scope

The instructor chose the labs plus the L15c shift log. That means:

- A new `code/src/ChyllaHaaseReactor.jl` module in the course package. My call: add it, and
  leave `code/src/FedBatchBioreactor.jl` in place, because week 12 and several committed
  lectures use it.
- The L13d code and data, which are built but not committed, are rebuilt for the new process.
- The 600 shift-log entries of L15c, the small reader trained on them, and the pretrained
  reader's vectors are regenerated for the new process, and the L15c lecture and example are
  updated.
- Weeks 1, 3, and 12 keep the cell-culture material, which is committed and pushed. The late
  course therefore carries two processes until the instructor decides otherwise.
