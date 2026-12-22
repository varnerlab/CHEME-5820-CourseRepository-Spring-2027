# Week 16 — Planning with a learned world model

Week 16 covers planning. The L16a lecture uses a trained world model to predict what a sequence of
controls would do, and searches for the sequence with the lowest predicted cost. The lecture corrects
the plan with new measurements, and shows how a planner exploits the errors of its model. The L16a
example plans the heater settings of a simulated tank, corrects the plan when the feed turns cold, and
lets the planner use heater settings that the model never saw. The L16b lab will be posted later in
the term.

The L16a example loads its trained world model from `L16a/data/tank-world-model.jld2`. The model is a
joint-embedding predictive architecture (JEPA) that was trained on simulated runs of the tank.

## Learning objectives

By the end of the week, students should be able to:

1. write planning as an optimization problem over a sequence of controls, with a world model in place of the real system;
2. search for a plan with the cross-entropy method, and correct the plan with new measurements; and
3. explain why a planner finds the errors of its model, and name three ways to protect a plan against them.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L16a | Mon. May 10 | Planning with a world model | [Lecture](L16a/CHEME-5820-L16a-Lecture-PlanningWithWorldModels-Spring-2027.ipynb) · [Heated tank planning example](L16a/CHEME-5820-L16a-Example-PlanTankTemperature-Spring-2027.ipynb) |
| L16b | Tue. May 11 | Lab | Posted later in the term |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia Setup.jl
```

Then validate week 16 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-16/runtests.jl
```
