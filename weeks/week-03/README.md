# Week 3 — Softmax regression and Bayesian decision-making

In L3a we derive softmax regression and train a classifier to read handwritten digits.
In L3b we compare that model with ten one-versus-rest logistic regression classifiers.

L3c opens on lap 49 at Sochi. We use a hypothetical weather forecast and a sector time to
decide whether to call Lando Norris into the pits. We then apply the same decision rule to
an etch chamber and a bank's check reader.

The L3c example measures how often the digit reader is right in each confidence range.
In L3d we test whether adjusting its confidence reduces the cost of mistakes and clerk reviews.
The digit data in `data/mnist-digits-1000.jld2` include 1,000 images of each digit.

## Learning objectives

By the end of the week, students should be able to complete six tasks.

1. Derive the cross-entropy loss and its gradient from the likelihood of a softmax model.
2. Train a softmax regression model with minibatch stochastic gradient descent and an L2 penalty.
3. Compare softmax and one-versus-rest classifiers using accuracy, confusion matrices and the sums of their scores.
4. Use Bayes' rule to update a probability and calculate the expected value of an observation.
5. Choose the action with the lowest expected cost and determine when that choice changes.
6. Assess calibration with a reliability diagram. Score probabilities with log loss and the Brier score, then test the effect of temperature scaling on decisions.

## Class-meeting sequence

| Meeting | Date | Topic | Notebooks |
|---|---|---|---|
| L3a | Mon. Feb. 8 | Softmax regression | [Lecture](L3a/CHEME-5820-L3a-Lecture-SoftmaxRegression-Spring-2027.ipynb) · [Example](L3a/CHEME-5820-L3a-Example-SoftmaxDigits-Spring-2027.ipynb) |
| L3b | Tue. Feb. 9 | Softmax regression versus one-versus-rest | [Lab](L3b/CHEME-5820-L3b-Lab-SoftmaxVersusOneVersusRest-Spring-2027.ipynb) |
| L3c | Wed. Feb. 10 | Bayesian Decision-Making at the Pit Wall | [Lecture](L3c/CHEME-5820-L3c-Lecture-CalibrationAndDecisions-Spring-2027.ipynb) · [Example](L3c/CHEME-5820-L3c-Example-OverconfidentDigits-Spring-2027.ipynb) |
| L3d | Thu. Feb. 11 | Calibrated decisions for a check-reading machine | [Lab](L3d/CHEME-5820-L3d-Lab-CalibratedCheckReading-Spring-2027.ipynb) |

## Read first from CHEME 5800

The L3a and L3c lectures build on these CHEME 5800 Fall 2026 meetings.

| Meeting | CHEME 5800 meeting | What it covers |
|---|---|---|
| L3a | [L9c](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-09/L9c) | Logistic regression, its likelihood and loss, and training by gradient descent |
| L3a | [L9d](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-09/L9d) | Logistic regression of the banknotes, trained by gradient descent |
| L3c | [L9d](https://github.com/varnerlab/CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-09/L9d) | The inspector band, which sends the banknotes with uncertain probabilities to a person |

## In-class work

| Meeting | What you do in the lab | What the lab check-in asks |
|---|---|---|
| L3b | Write the softmax function, the cross-entropy loss, and its gradient in `L3b/src/Compute.jl`, check the gradient against central differences, and compare a softmax model with ten one-versus-rest classifiers | The three discussion activities, your partner's name, and the check-in number |
| L3d | Write the six calibration and decision functions in `L3d/src/Compute.jl`, fit a temperature on the validation digits, and decide which test digits go to a clerk | The three discussion activities, your partner's name, and the check-in number |

The weekly bundle includes the reference solutions `L3b/src/Compute-solution.jl` and
`L3d/src/Compute-solution.jl` beside the student files `L3b/src/Compute.jl` and
`L3d/src/Compute.jl`. Each lab notebook loads the student file.

## Preparation and validation

Install the course environment once from the repository or extracted bundle root:

```bash
julia Setup.jl
```

Then validate week 3 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-03/runtests.jl
```
