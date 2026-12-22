# Week 16 — Planning with a learned world model

The L16a lecture uses a trained world model to predict what a sequence of
controls would do, and searches for the sequence with the lowest predicted cost. The lecture corrects
the plan with new measurements and shows how a planner exploits the errors of its model.

The L16a example plans heater settings for a simulated tank and corrects the plan when the feed
turns cold. It loads the trained joint-embedding predictive architecture (JEPA) from
`L16a/data/tank-world-model.jld2`.

The L16b lab uses the L14d model in `L16b/data/reactor-jepa.jld2` to plan the monomer feed for
a polymerization batch. Students search 11,440 schedules that deliver the same charge. They check
the selected schedule against the 0.6 K temperature tolerance in the Chylla-Haase simulator.

## Learning objectives

By the end of the week, students should be able to:

1. write planning as an optimization problem over a sequence of controls, with a world model in place of the real system;
2. search for a plan with the cross-entropy method, and correct the plan with new measurements; and
3. explain why a planner finds the errors of its model, and name three ways to protect a plan against them.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L16a | Mon. May 10 | Planning with a world model | [Lecture](L16a/CHEME-5820-L16a-Lecture-PlanningWithWorldModels-Spring-2027.ipynb) · [Heated tank planning example](L16a/CHEME-5820-L16a-Example-PlanTankTemperature-Spring-2027.ipynb) |
| L16b | Tue. May 11 | Planning the Monomer Feed with a Learned World Model | [Lab](L16b/CHEME-5820-L16b-Lab-FeedPlanning-Spring-2027.ipynb) · [Lab solution](L16b/CHEME-5820-L16b-Lab-FeedPlanningSolution-Spring-2027.ipynb) |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L16b | Schedule a fixed monomer charge, then check the model’s preferred plan on the reactor simulator | The three discussion activities, your partner's name, and the check-in number |

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia Setup.jl
```

Then validate week 16 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-16/runtests.jl
```
