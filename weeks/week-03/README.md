# Week 3 — Softmax regression and calibrated decisions

Week 3 extends logistic regression from two classes to many, and tests whether the predicted
probabilities can be trusted. The L3a lecture derives softmax regression, and its example trains a
softmax model on images of handwritten digits. The L3b lab compares a softmax model with ten
one-versus-rest logistic regression classifiers. The L3c lecture develops calibration, proper
scoring rules, temperature scaling, and decisions with a cost matrix. The L3d lab uses calibration,
temperature scaling, and a cost matrix to decide which digits a bank's check-reading machine sends
to a clerk. All four meetings use the digits file
`data/mnist-digits-1000.jld2`, which holds 1,000 images of each digit from the MNIST dataset.

## Learning objectives

By the end of the week, students should be able to:

1. derive the softmax model, the cross-entropy loss, and its gradient from maximum likelihood;
2. train a softmax regression model with minibatch stochastic gradient descent and an L2 penalty;
3. compare a softmax model with one-versus-rest binary classifiers by their accuracy, their confusion matrices, and the sums of their scores;
4. measure the calibration of a classifier with a reliability diagram and the expected calibration error;
5. score predicted probabilities with the log loss and the Brier score, and fit a temperature on validation data; and
6. choose the action with the minimum expected cost under a cost matrix.

## Class-meeting sequence

| Meeting | Day | Topic | Notebooks |
|---|---|---|---|
| L3a | Mon. | Softmax regression | [Lecture](L3a/CHEME-5820-L3a-Lecture-SoftmaxRegression-Spring-2027.ipynb) · [Example](L3a/CHEME-5820-L3a-Example-SoftmaxDigits-Spring-2027.ipynb) |
| L3b | Tue. | Softmax regression versus one-versus-rest | [Lab](L3b/CHEME-5820-L3b-Lab-SoftmaxVersusOneVersusRest-Spring-2027.ipynb) |
| L3c | Wed. | Calibration and decisions | [Lecture](L3c/CHEME-5820-L3c-Lecture-CalibrationAndDecisions-Spring-2027.ipynb) · [Example](L3c/CHEME-5820-L3c-Example-OverconfidentDigits-Spring-2027.ipynb) |
| L3d | Thu. | Calibrated decisions for a check-reading machine | [Lab](L3d/CHEME-5820-L3d-Lab-CalibratedCheckReading-Spring-2027.ipynb) |

The dates will be added when the Cornell Registrar posts the Spring 2027 calendar.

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
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Then validate week 3 from the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-03/runtests.jl
```
