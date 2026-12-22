# Plan: the five remaining labs, on the polymerization reactor

Written 2026-12-22, for whoever builds these next. Everything named here as finished is
committed: `868654f` added the simulator, `bdcdef0` retargeted L13d, and `993fea2` added the
four lectures and their examples.

## Why the reactor

The labs of weeks 13 to 16 were designed around the fed-batch cell-culture simulator in
`code/src/FedBatchBioreactor.jl`. The instructor asked for a process that is not biological.
Two measurements supported the change. The cell-culture batches under feed policies barely
differ: over 400 runs the final titer spans 2447 to 2821 mg/L and 393 of them clear 2500 mg/L,
so the decision questions of L15d had almost no spread. The runs also carry no hidden operating
state worth inferring, which L14b and L14d both need.

The other biological material in the course stays. Week 12, the `FedBatchBioreactor` and
`HockinMannModel` submodules, `FluxBalance.jl`, `GeneNetworks.jl`, and the mentions in the L1a
and L3c lectures are all unchanged by this plan. The new reactor module was added beside the
bioreactor, not in place of it.

## Read these first

- `AGENTS.md` and `CLAUDE.md` for the lab rules and the prose density limits.
- `instructor/NOTEBOOK-STYLE-GUIDE.md`, the notebook style guide. Its relative links point into
  the CHEME 5660 repository and into the Spring 2026 offering of CHEME 5820 and do not resolve
  here; read the notebooks listed below instead.
- `docs/superpowers/specs/2026-12-09-spring-2027-course-design.md`, sections 5.4 and 6.1 to 6.5.
- `docs/superpowers/specs/2026-12-22-polymer-reactor-labs-design.md` for the reactor design and
  its four literature sources.
- `instructor/canvas/CHECK-IN-TEMPLATE.txt` with `instructor/canvas/L8d-check-in.txt` for the
  Canvas text.

## Notebooks in this repository to read before writing one

The style guide's own examples live in other repositories. These are the ones here, and the
instructor has read and edited all of them.

- Lecture voice and structure: `weeks/week-02/L2a/CHEME-5820-L2a-Lecture-SpectralClustering-Spring-2027.ipynb`.
  The instructor revised this one by hand; copy its shape, its headings and its sentence length.
- A lecture on a model of this kind: `weeks/week-13/L13c/CHEME-5820-L13c-Lecture-StructuredStateSpaceModels-Spring-2027.ipynb`,
  the nearest topic to L13d, with `weeks/week-13/L13c/CHEME-5820-L13c-Example-S4LanguageModel-Spring-2027.ipynb`.
- An example notebook: `weeks/week-02/L2c/CHEME-5820-L2c-Example-BanknoteLDA-Spring-2027.ipynb`.
- The lab to copy: `weeks/week-08/L8d/CHEME-5820-L8d-Lab-DiffusionVersusStochasticAttention-Spring-2027.ipynb`
  with its `src/Compute.jl`, `src/Compute-solution.jl`, `src/CheckIn.jl` and `Include.jl`.
- A lab that ships a solution notebook too, which these five labs do:
  `weeks/week-15/L15b/CHEME-5820-L15b-Lab-MUTAGGraphNetwork-Spring-2027.ipynb` and
  `...MUTAGGraphNetworkSolution-Spring-2027.ipynb`.
- The two examples whose source L14d and L15d extend:
  `weeks/week-14/L14c/CHEME-5820-L14c-Example-HeatedTankJEPA-Spring-2027.ipynb` and
  `weeks/week-15/L15c/CHEME-5820-L15c-Example-ShiftLogDecisions-Spring-2027.ipynb`.

## The simulator, already built

`code/src/ChyllaHaaseReactor.jl` simulates the Chylla-Haase semi-batch polymerization reactor,
an industrial temperature control benchmark. One batch runs in 2.4 ms.

- Five states: monomer mass, polymer mass, reactor temperature, coolant outlet, coolant inlet.
  Explicit Euler at 0.5 s, with ring buffers for the two transport delays.
- The control is the monomer feed rate, one value per minute. A cascade of two
  proportional-integral controllers holds the setpoint. The gains `gain = 16.0` and
  `reset = 0.05` were tuned over both polymers, all five fouling states, both seasons, and the
  whole impurity range; the best achievable worst case is about 1 K, which is why the published
  papers add feedforward control.
- Four disturbances vary between batches: the impurity of the monomer between 0.8 and 1.2, the
  fouling of the wall over five batches between cleanings, the season, and the delays.
- The plant measures the reactor temperature, both coolant temperatures, the valve position and
  the feed rate. It does not measure the monomer and polymer masses, the conversion, the
  viscosity, the heat transfer coefficient, the reaction heat, the impurity, or the fouling.
- Do not replace the smooth polynomial heat-up with a straight ramp. The ramp overshoots and the
  overshoot then dominates every error metric in every lab.
- `simulate(...)` refuses a schedule delivering more than 63.4 kg of monomer, which is what the
  30-gallon reactor holds on top of the charge.

## Findings that constrain the labs

All measured on 2026-12-22. Do not relitigate them.

- Do not forecast the valve position. The baseline explains about a quarter of it: a scaled
  error of 0.088 against a spread of 0.103. The valve answers a tiny temperature error with a
  large move.
- Record every ten seconds, not every minute. At one-minute sampling the valve jumps as much as
  31 percent between samples against a range of 57. Each batch is then 1200 steps.
- The impurity is not the error floor. Adding the impurity and the fouling to the inputs moved
  the whole-run error from 0.0571 to 0.0571.
- Under the published recipe the 0.6 K tolerance holds in 148 of 200 batches. Under varied feed
  schedules it holds in 99 of 300, the peak deviation runs from 0.15 to 26.6 K, and 64 of 300
  saturate the cooling.
- A three-way label of cooling-limited, feed-limited and holding splits 64 / 137 / 99.
- Sixty minutes of sensors give a probe R-squared of 0.72 for the fouling state and 0.19 for the
  impurity, so the hidden state is partly visible and worth learning.

## Each lab needs

`Include.jl`, `src/Compute.jl` with TODO steps that throw until completed,
`src/Compute-solution.jl`, `src/CheckIn.jl`, the notebook, an
`instructor/canvas/LXx-check-in.txt`, the week README and `release.toml` updates, and tests in
that week's validation. Exactly three discussion activities per lab, in the order Predict,
Check, Explain, each one markdown cell opening with
`> __Discussion activity (pairs, 3 minutes):__`. The last code cell is the standard two-line
check-in cell. A student lab that stops at a TODO cell goes in `BUNDLE_STOPS_AT_TODO` in
`instructor/validation/run_bundle_labs.jl`.

## The five labs

1. **L13d**, week 13. The code, the batch file and the three checkpoints are committed. What is
   missing is the lab itself. The comparison is in `instructor/models/l13d-report.toml`:
   whole-run errors of 0.0496 for the fixed memory with a linear readout, 0.0517 with a
   nonlinear readout, 0.0353 for the learned memory, and 0.0215 for deep S4. Training takes 58 s,
   152 s and 214 s. Student functions: two or three small ones over the supplied modules, for
   example the discrete eigenvalue of a learned mode and its memory half-life in minutes.
2. **L14b**, week 14. Contrastive learning on 30-minute windows of the recorded signals. A
   positive pair is two noisy copies of one window. The student writes the InfoNCE loss, a mean
   similarity that detects collapse, and a linear probe. Show the embedding recovering the
   fouling state and beating hand-picked summary numbers.
3. **L14d**, week 14. A joint embedding predictive model, extending
   `weeks/week-14/L14c/src/JEPA.jl`. The context is the first 40 minutes. The predictor steps
   one day of the batch forward under the planned feed, so that L16b can roll it. The student
   writes the prediction loss and the variance and covariance penalties. Save a checkpoint for
   L15d and L16b.
4. **L15d**, week 15. Per-question decision heads, extending
   `weeks/week-15/L15c/src/Decision.jl`, reading the L14d embedding and summary numbers. Noul:
   does the batch hold 0.6 K. Choice: cooling-limited, feed-limited, or holding. Score: a
   four-band peak deviation. Train on the early batches since cleaning and test on the fifth
   for a real shift, then calibrate.
5. **L16b**, week 16. Plan the feed schedule with the learned model to consume the charge early
   while holding tolerance, then check the plan on the simulator. Hold the total charge fixed so
   that the plan only chooses timing. Show the planner proposing a schedule the simulator breaks.

## Also needed for content complete

- Five Canvas files: `instructor/canvas/L13d-check-in.txt` and the same for L14b, L14d, L15d
  and L16b. Twenty-three others exist to copy from.
- Four week READMEs still say "Posted later in the term" in their lab rows: week 13 for L13d,
  week 14 for L14b and L14d, week 15 for L15d, week 16 for L16b.
- Each of those weeks' `release.toml` needs the lab paths in `student_paths` and a version bump.
  `test_week_bundles.py` checks that the version matches the number of meetings in the bundle.
- Regenerate the L15c shift log for the reactor: the 600 entries, the small reader, and the
  pretrained vectors, with `instructor/data/make_week15_log.jl`,
  `instructor/models/train_l15c.jl` and `instructor/models/export_l15c_vectors.py`. Then update
  the L15c lecture and example. The instructor chose this so all of week 15 runs on the reactor.
- The root README still calls week 15 "a calibrated decision model for bioreactor runs", which
  the L15c change makes wrong.
- The course design spec expects the L13d two-by-two to separate on both axes, and it does not.
  A nonlinear readout on fixed memory is slightly worse than a linear one, 0.0517 against
  0.0496, and only pays off once the memory is learned. It is the best of the four at
  forecasting the peak deviation, 0.73 K against 1.07 K. Correct the spec and write the lab to
  match.

## Validation

Run each touched week's `instructor/validation/week-NN/runtests.jl`, plus
`test_week_data.jl`, `test_week_13_models.jl`, `test_week_bundles.py`, and
`notebook_style_check.py` on every notebook. Notebooks commit with no outputs and the
`julia-cheme5820` kernel. Julia 1.12 is not installed on the instructor's machine, so this work
was checked on 1.13.5 only; nothing but 1.12 may rewrite `Manifest.toml`. Do not push or tag
without the instructor's go-ahead.
