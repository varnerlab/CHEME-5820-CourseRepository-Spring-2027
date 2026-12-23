# CHEME 5820 · Spring 2027 · Plan for the next session

**Resume with an instructor review of [L3c — Bayesian Decision-Making at the Pit Wall](../../../weeks/week-03/L3c/CHEME-5820-L3c-Lecture-CalibrationAndDecisions-Spring-2027.ipynb) and its [28 slides](../../../weeks/week-03/L3c/slides/CHEME-5820-L3c-Slides-Spring-2027.pdf).**
Pause on slide 2 for the first pit call and slide 8 for a second vote.
Check whether students can explain the change before revealing Bayes' rule on slide 9.

## Decisions to preserve

Keep the [weekly schedule](../specs/2026-12-22-course-comparison.md#weekly-teaching-plan)
with 28 lectures, 33 example notebooks and 28 labs. Keep L1a's *Remember, Draw, Write*
opening and the full L6c–L7b Boltzmann sequence. Retain both word embedding pairs, spiking
networks and the separate RNN and LSTM labs.

Use F1 to introduce a decision, then ask how an engineer would use the same method.
Students should be able to identify what they can observe, which actions are allowed and
what a mistake costs in each setting.

## Completed locally on December 22

The Sochi case now opens L3c. Students use hypothetical probabilities and costs to update
the forecast, value the sector time and explain why the same probability leads to a different
decision in semiconductor manufacturing. Calibration enters when the digit reader underestimates
the number of errors near the clerk review threshold.

The digit example and L3d lab are unchanged. The scoring-rule proofs and ordered answers
remain available as further reading. For a shorter lecture, go from slide 24 to slide 28.

Week 3 validation, the 15 [Julia pilot](../../../instructor/pilots/sochi_and_etch.jl) checks and
the local bundle check passed. The changes remain uncommitted and unpublished.

## Proposed work in teaching order

| When | What to develop | How to check it |
|---|---|---|
| After L12d | **Optional F1 causal inference example.** Compare pitting now with waiting one lap. | Compare pooled results with results adjusted for initial rain. Replay both actions under identical simulated weather, then ask how to test a bioreactor feed change. |
| Weeks 13–14, tentative | **One More Lot?** Develop the semiconductor problem set in the separate assignment repository. Supply the decision functions and a worked update. | Evaluate the value of a second monitor wafer. Compare fixed and measurement-based cleaning policies under the same mandatory holds on unseen runs. |
| After L15c | **Optional F1 neuro-symbolic search example.** Rank plans with a neural model and enforce tyre availability and pit entry rules. | Give the highest score to an unavailable tyre set. Ask how a materials scientist would handle an unavailable instrument. |
| In L16b | **Optional reactor agent extension.** Use attention to retrieve similar batches and choose which feed schedule to simulate next. | Compare with a fixed ranking on held-out batches. Stop within five simulator calls and return a verified plan or request review. |

**First new build after the lecture review.** Prototype the causal example with the
[simulated race log](../specs/2026-12-22-reasoning-and-agency-proposal.md#causal-inference).
Check that the apparent effect of pitting reverses when both strategies face the same mix
of light and heavy rain. Keep that comparison separate from the time-loss calculation in L3c.
