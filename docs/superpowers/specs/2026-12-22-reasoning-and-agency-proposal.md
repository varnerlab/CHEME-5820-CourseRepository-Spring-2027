# Reasoning and agency in CHEME 5820

**Historical draft, December 22, 2026.** The [current plan](../plans/2026-12-22-bayesian-decisions-and-agency.md)
supersedes the schedule and build order below. Sochi now opens L3c, and the Boltzmann
lectures and labs stay in place. The worked examples remain useful for the proposed extensions.

## Keep the opening and return to it in the last lab

Keep [L1a](../../../weeks/week-01/L1a/) and its live demo as they are. Students restore a damaged
digit, draw a digit from noise, and find the same attention calculation inside a transformer
writing Shakespeare. Keep **Remember, Draw, Write** in that order.

Return to that calculation in the final lab. A student who can explain how a covered digit retrieves
a memory can now ask which earlier reactor batches resemble the first 40 minutes of this one.
The agent uses those past outcomes to choose which feed schedule to check next.

If the schedule is adopted, update the affected topic labels on the course map. Two sentences
in the overview still describe the capstone as a bioreactor exercise, although the final lab now
uses a polymerization reactor. Both corrections leave the attention demonstration intact.

## Where the four pairs fit

The proposal keeps 28 lectures and 28 labs. Each row represents a lecture followed by its lab,
with the four new pairs in bold. Weeks 1–5, 8, 13, and 14 keep their current topics and dates.

| Meetings | Dates | Lecture | Lab |
|---|---|---|---|
| L6a/b | Mar 1–2 | Modern Hopfield networks and attention | Generate synthetic market observations |
| **L6c/d** | **Mar 3–4** | **Bayesian inference and the value of information** | Use sector times to decide whether to pit |
| L7a/b | Mar 8–9 | Boltzmann machines and restricted Boltzmann machines | Sample a trained restricted model and measure reconstruction error |
| L7c/d | Mar 10–11 | Langevin dynamics and stochastic attention | Retrieve and generate digits |
| L9a/b | Mar 22–23 | Word embeddings and negative sampling | Compare continuous bag of words and skip-gram on the chemistry corpus |
| L9c/d | Mar 24–25 | Autoencoders | Compare reconstructions and modify face embeddings |
| **L11a/b** | **Apr 5–6** | **Causal inference** | Estimate the effect of pitting now versus waiting |
| **L11c/d** | **Apr 7–8** | **Neuro-symbolic reasoning and search** | Plan tyre changes under uncertain weather |
| L12a/b | Apr 12–13 | Recurrent networks and gated memory | Compare two recurrent networks on the same forecasting task |
| L12c/d | Apr 14–15 | Graph neural networks | Classify molecular graphs |
| L15a/b | May 3–4 | Calibrated decisions (System One) | Check predictions as the reactor wall fouls |
| L15c/d | May 5–6 | Planning with a world model (System Two) | Rank feed schedules and test the preferred plan |
| **L16a/b** | **May 10–11** | **An agent that remembers, plans, and checks its decisions** | Choose which schedules to simulate and when to stop |

Moving graph networks just after recurrent networks preserves the comparison between sequences and
graphs. The two decision labs can then share Week 15. Students reach the agent with a trained
encoder, a decision model, and a planner, each supplied in the final bundle.

## Box this lap or stay out?

On lap 49 of the 2021 Russian Grand Prix in Sochi, Lando Norris leads Lewis Hamilton.
Valtteri Bottas has already switched to intermediate tyres. His times through individual
sections of the circuit give the [teams on the pit wall](https://www.formula1.com/en/latest/article/unpicking-the-six-laps-that-turned-the-russian-gp-upside-down-and-how-bottas.1pDfX3cUW64xBYTRXpOC5x) evidence about grip in the rain.

Pause before the pit entry. **Do you bring Norris in for intermediates or leave him on slicks
for another lap?** Ask pairs to commit to a call and name one observation that would change it.

Explain that slicks are dry-weather tyres and intermediates are tyres for a wet track. A pit stop
costs time, while the wrong tyres can cost time on every remaining lap. Supply a track diagram
and the same timing information to everyone, including students who have never seen a race.

Use the race for context. The numbers below are invented for the classroom, and the simulator
generates alternative weather histories. Assess each call using the information available when
the team made it.

### Bayesian inference and the value of information

In a simplified model, compare each call with the faster choice for the weather that follows.
Switching now costs 12 extra seconds if the rain eases. Waiting one lap costs 24 extra seconds
if it intensifies.

Let *p* be the probability that the rain intensifies. The expected losses are 12(1 − *p*)
seconds for pitting and 24*p* seconds for waiting. Pit above a probability of one third, wait
below it, and accept either action at equality.

Start at a probability of 25%. A positive signal means that a car on intermediates is faster
than a specified car on slicks through the same sector. In the exercise, this happens 80% of
the time if the rain will intensify and 20% if it will ease.

- **Predict.** Before the signal, waiting costs 6 seconds in expectation and pitting costs 9.
- **Check.** A positive signal raises the probability to 4/7 and changes the call to pit.
  A negative signal lowers it to 1/13 and the team stays out.
- **Explain.** The signal is positive with probability 0.35. Averaging the best decision in
  each branch gives an expected loss of 3 seconds. The signal is worth 3 seconds if it arrives
  before the pit decision.

Close with an engineering question. A factory uses a test wafer to check whether an etching
process has drifted outside its target range. If the probability of drift is also 4/7, should
the engineer stop production?

### Causal inference

Would pitting have helped the same driver in the same conditions? Give students a separate log
of 200 simulated decisions. Within each initial rain category the simulator randomly assigns
some drivers to pit immediately and the rest to wait one lap.

Count a loss when a car finishes more than ten seconds behind a fixed reference time for that
scenario. Both groups use the same continuation policy after the opening decision. This
exercise uses a binary outcome instead of the time loss in the first exercise.

| Rain before the call | Losses after waiting | Losses after pitting |
|---|---:|---:|
| Light | 8 of 80 | 4 of 20 |
| Heavy | 16 of 20 | 32 of 80 |

The raw loss rates are 24% after waiting and 36% after pitting. With equal weight on light and
heavy rain for each action, the rates become 45% and 30%. Pitting looks worse in the pooled
records because drivers pit disproportionately often in heavy rain.

Have students replay both actions from the same simulated state under the same future weather.
Ask why the better action differs between light and heavy rain. Then ask which pre-decision
measurements they would need to evaluate a cleaning policy from factory records.

### Neuro-symbolic reasoning and search

A supplied neural network ranks strategies using lap times, weather signals, and the gap to the
car behind. Students encode the available tyre sets, remaining laps, and whether the car has
passed pit entry. These are explicit constraints of the classroom simulator.

Check whether the network's top choice is permitted, including a case where it requests an
unavailable tyre set. Compare the fastest permitted plan it predicts with a two-lap search
that can respond to a new weather signal. Run both strategies under the same simulated weather.

End by asking what should happen if a model recommends an unavailable instrument in a materials lab.
Students identify which part of the search they can keep and which rules they must replace.

## Where else does the method apply?

End each F1 lab with a short transfer question in the existing Explain activity. Have students
identify the quantity they cannot observe, the evidence they can obtain, the actions they can
take, and the cost of a wrong decision. Use one column below as the unfamiliar setting.

| Decision element | F1 strategy | Semiconductor manufacturing | Materials discovery |
|---|---|---|---|
| Hidden quantity | How the rain will develop | Whether the etch process has drifted | The true conductivity of a candidate electrolyte |
| Evidence | Sector times and radar | Measurements on a monitor wafer | Repeated conductivity measurements |
| Choice | Pit now or wait one lap | Clean now or process one more lot | Repeat a measurement or test a new formulation |
| Objective | Minimize expected time lost | Minimize expected downtime and yield losses in dollars | Find a high-conductivity formulation within the experiment budget |
| Constraints | Pit entry and tyre inventory | Tool availability and mandatory quality holds | Composition limits and instrument time |

The same Julia routines can update probabilities, compute expected losses, and search permissible
actions. Each application supplies its own observations, probabilities, consequences, and rules.
The materials case also needs a model of measurement uncertainty across candidate formulations.

## Proposed chemical engineering problem set — One More Lot?

An etch chamber processes wafers in groups called lots. Before the next lot, an engineer measures
the depth removed from a monitor wafer during a timed etch. Students compute the etch rate in
nanometers per minute and compare it with a target range.

Supply a synthetic run log, a measurement model, and a small simulator. In the log, the simulator
randomizes cleaning within groups defined by the last monitor reading and the number of lots
since cleaning. Include both actions in each group eligible for continued operation.

1. **Infer process drift.** Reuse the Bayesian update from the race. Begin with the same prior
   and signal probabilities and compute the probability of drift after an abnormal measurement.
2. **Estimate the effect of cleaning.** Within each eligible group, estimate how cleaning changes
   the fraction of wafers rejected in the next lot. Average with the same group weights under
   both actions and check the estimate with paired simulator runs.
3. **Choose a policy.** Compare fixed and measurement-based cleaning schedules under the same
   mandatory quality holds. Report average cost per lot, rejected wafers, and downtime on unseen
   production runs.

**Instructor check.** For a lot with no mandatory hold, suppose an unnecessary cleaning costs
$6,000 and processing one more lot after drift costs $4,000. Set the extra loss to zero for the
better action in each state. These are hypothetical costs.

The threshold for cleaning is 60%. The same positive signal gives a probability of 4/7 in both
examples. The strategist pits, while the engineer processes one more lot.

Ask students to explain the different decisions and identify the code they reused.
Keep the student handout, data, tests, and solution in the separate assignment repository
described in the [course README](../../../README.md#assignments-and-practicum).

## Final agent — Which plan should it check next?

Return briefly to the pit wall. Give the strategist a new sector time after a decision to stay
out and ask which parts of the plan it should reconsider. Then give the agent a different
engineering objective and a limited number of simulator calls.

In the lab, give the agent five calls to the polymerization reactor simulator. The goal is to
consume monomer early while keeping the peak absolute temperature deviation within 0.6 K.
Each call tests one candidate under the same simulated batch conditions.

1. **Retrieve.** Encode the first 40 minutes of the current batch. Use the attention calculation
   from the transformer demo to compare this vector with archived batch encodings and average
   the corresponding forecast errors. Use past simulated batches only.
2. **Choose and check.** The fast model estimates the probability of meeting the tolerance.
   The world model predicts early consumption and peak deviation. Students use the retrieved
   errors to prioritize a check, call the simulator, and decide whether to spend another call.
3. **Decide.** Return the best verified schedule found or request review if none passed.
   Report the calls used, the peak deviation, and the early consumption score of any returned plan.
   Explain what remains unknown about untested schedules.

Compare the agent with a policy that checks the planner's five highest-ranked candidates in order.
Give both policies the same candidate list and five-call limit. On held-out batches, measure
how often each policy finds a feasible schedule and how much monomer the selected plan consumes early.

Prepare an offline archive by simulating the same small set of candidate schedules on earlier
batches. For each schedule, store the observed peak deviation minus the world model's prediction.
Only the simulator tool can reveal outcomes for the current batch.

## What makes room

- **Boltzmann machines.** Keep the three-node exact calculation as a lecture example, then use
  the restricted model for block Gibbs sampling. Retain the comparison between training data
  and model samples for the classifier energy example. Move the full derivation to optional material.
- **Word embeddings.** Show the two prediction directions of continuous bag of words and
  skip-gram on one sentence. Keep negative sampling for contrastive learning. Make the full GloVe
  treatment and analogy exercise optional.
- **Spiking networks.** Keep the spiking memory example as optional material alongside associative
  memory. It has no required downstream computation.
- **Recurrent networks.** Keep the recurrence, gradient propagation, and gate equations of a
  long short-term memory (LSTM) network. Compare an Elman network, an LSTM, and a simple baseline
  on the same forecasting task. The current labs use different datasets, which means the comparison
  needs new reference results.

## Instructor pilot and next steps

The [Julia pilot](../../../instructor/pilots/sochi_and_etch.jl) uses one Bayesian update and
the existing minimum expected cost rule from the calibration lab. Run it from the repository root.

```sh
julia --project=. instructor/pilots/sochi_and_etch.jl
```

The sector signal saves 3 seconds in expectation. With a single monitor wafer, both possible
readings lead to processing another lot. That reading alone has zero expected value for this
one decision.

**Would you pay $1,000 for a second wafer after an abnormal first result?** Assume the chamber state
stays fixed and the readings are independent given that state. A second abnormal reading raises
the probability of drift from 4/7 to 16/19, and a normal reading returns it to 1/4.

Cleaning is optimal only after two abnormal readings in this model. After the first abnormal
reading, a second test saves about $1,314 in expectation, or $314 after the test fee.
Ask whether the answer would change if both readings shared the same instrument error.

### Build order

1. **Develop L6c/d with the Week 3 cost rule bundled locally.** Ask students to make a call
   before revealing the sector signal. Have them implement the Bayesian update and compute
   the value of the signal.
2. **Build the two Week 11 labs around a common race simulator.** Use paired weather histories
   for causal comparisons. Test the tyre constraints before adding the neural ranking model.
3. **Develop One More Lot? in the assignment repository.** Require students to reuse their
   inference and decision functions. Reserve the second wafer question for the assignment.
4. **Test the reactor agent before moving the existing meetings.** Compare it with fixed rankings
   and uniform attention weights on held-out batches. Check that each result can change the next
   choice and that the agent stops within five calls.
5. **Fit the material into the calendar.** Trial the combined recurrent networks lab with two
   trained models on one dataset. Then check the seven affected weekly bundles, including slides,
   data, check-ins, and reference solutions.
