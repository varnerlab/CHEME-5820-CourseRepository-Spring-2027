# Student code for the L3d lab. Complete the TODO steps in the six functions
# reliability_table(...), expected_calibration_error(...), log_loss(...), brier_score(...),
# fit_temperature(...), and minimum_expected_cost_decision(...). The function softmax(...) is
# complete, and your fit_temperature(...) calls softmax(...). Save this file, then rerun the setup
# cell of the notebook to load your changes. The test cells of the notebook check your functions.

module L3dCalibration

using DataFrames

"""
    softmax(Z::Matrix{Float64}) -> Matrix{Float64}

Compute the softmax of each row of the logit matrix `Z`: entry `(i, j)` of the result is
`exp(Z[i, j]) / Σₖ exp(Z[i, k])`. The function subtracts the largest logit of each row before it
takes the exponentials, so that no exponential overflows. The subtraction does not change the result.

### Arguments
- `Z::Matrix{Float64}`: the logits, one row per example and one column per class.

### Returns
- `Matrix{Float64}`: the class probabilities, one row per example. Each row adds up to one.
"""
function softmax(Z::Matrix{Float64})::Matrix{Float64}

    # initialize -
    (n, K) = size(Z);
    P = zeros(n, K);

    # the softmax of each row, after subtracting the largest logit of the row -
    for i ∈ 1:n
        shifted = Z[i, :] .- maximum(Z[i, :]);
        numerators = exp.(shifted);
        P[i, :] = numerators ./ sum(numerators);
    end

    return P;
end

"""
    reliability_table(confidence::Vector{Float64}, correct::Vector{Bool}; number_of_bins::Int = 10) -> DataFrame

Group the examples into `B` equal-width confidence bins, where `B` is `number_of_bins`. Bin `b` holds
the confidences in `((b - 1)/B, b/B]`, and an example with a confidence of `0` goes in the first bin.

### Arguments
- `confidence::Vector{Float64}`: the confidence of each example, its largest class probability.
- `correct::Vector{Bool}`: `true` when the predicted class of the example is its true class.
- `number_of_bins::Int`: the number of bins `B`.

### Returns
- `DataFrame`: one row per bin, with the columns `lower`, `upper`, `count`, `mean_confidence`, and
  `accuracy`. The mean confidence and the accuracy of an empty bin are `NaN`.
"""
function reliability_table(confidence::Vector{Float64}, correct::Vector{Bool}; number_of_bins::Int = 10)::DataFrame

    # TODO 1: make the bin edges, lower = collect(0:(B - 1)) ./ B and upper = collect(1:B) ./ B, where
    # B = number_of_bins, and the vectors count = zeros(Int, B), total_confidence = zeros(B), and
    # total_correct = zeros(B).
    # TODO 2: for each example i, find the bin b with lower[b] < confidence[i] <= upper[b] (b = 1 when
    # confidence[i] is 0). Add 1 to count[b], confidence[i] to total_confidence[b], and 1 to
    # total_correct[b] when correct[i] is true.
    # TODO 3: for each bin with count[b] > 0, compute mean_confidence[b] = total_confidence[b] / count[b]
    # and accuracy[b] = total_correct[b] / count[b]. Start both vectors from fill(NaN, B), so that an
    # empty bin keeps NaN.
    # TODO 4: return DataFrame(lower = lower, upper = upper, count = count,
    # mean_confidence = mean_confidence, accuracy = accuracy).

    throw(ErrorException("Oooops! The `reliability_table(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
end

"""
    expected_calibration_error(confidence::Vector{Float64}, correct::Vector{Bool}; number_of_bins::Int = 10) -> Float64

Compute the expected calibration error: the sum over the nonempty bins of
`(count / n) * |accuracy - mean_confidence|`, where `n` is the number of examples and the bins come
from the `reliability_table(...)` function.

### Arguments
- `confidence::Vector{Float64}`: the confidence of each example, its largest class probability.
- `correct::Vector{Bool}`: `true` when the predicted class of the example is its true class.
- `number_of_bins::Int`: the number of bins.

### Returns
- `Float64`: the expected calibration error, between `0` and `1`.
"""
function expected_calibration_error(confidence::Vector{Float64}, correct::Vector{Bool}; number_of_bins::Int = 10)::Float64

    # TODO 1: make the table of bins with your reliability_table(confidence, correct;
    # number_of_bins = number_of_bins), and set ece = 0.0.
    # TODO 2: for each bin with table.count[b] > 0, add (table.count[b] / n) times
    # abs(table.accuracy[b] - table.mean_confidence[b]) to ece, where n = length(confidence).
    # TODO 3: return ece.

    throw(ErrorException("Oooops! The `expected_calibration_error(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
end

"""
    log_loss(P::Matrix{Float64}, labels::Vector{Int}) -> Float64

Compute the average log loss of the class probabilities `P`: the mean over the examples of
`-log(P[i, labels[i]])`. The function replaces a probability below `1e-12` with `1e-12`, so that
the loss stays finite.

### Arguments
- `P::Matrix{Float64}`: the class probabilities, one row per example.
- `labels::Vector{Int}`: the true class label of each example, from `1` to the number of classes.

### Returns
- `Float64`: the average log loss.
"""
function log_loss(P::Matrix{Float64}, labels::Vector{Int})::Float64

    # TODO 1: set total = 0.0, and for each example i, subtract log(max(P[i, labels[i]], 1e-12))
    # from total.
    # TODO 2: return total / n, where n = size(P, 1).

    throw(ErrorException("Oooops! The `log_loss(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
end

"""
    brier_score(P::Matrix{Float64}, labels::Vector{Int}) -> Float64

Compute the average Brier score of the class probabilities `P`: the mean over the examples of the
sum of the squared differences between row `i` of `P` and the one-hot vector of `labels[i]`.

### Arguments
- `P::Matrix{Float64}`: the class probabilities, one row per example.
- `labels::Vector{Int}`: the true class label of each example, from `1` to the number of classes.

### Returns
- `Float64`: the average Brier score, between `0` and `2`.
"""
function brier_score(P::Matrix{Float64}, labels::Vector{Int})::Float64

    # TODO 1: set total = 0.0. For each example i, make the one-hot vector e = zeros(K) with
    # e[labels[i]] = 1.0, where K = size(P, 2), and add sum((P[i, :] .- e) .^ 2) to total.
    # TODO 2: return total / n, where n = size(P, 1).

    throw(ErrorException("Oooops! The `brier_score(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
end

"""
    fit_temperature(Z::Matrix{Float64}, labels::Vector{Int}; temperatures = 0.25:0.01:5.0) -> Float64

Find the temperature `T` on the grid `temperatures` with the smallest average log loss of the
probabilities `softmax(Z ./ T)`.

### Arguments
- `Z::Matrix{Float64}`: the logits, one row per example.
- `labels::Vector{Int}`: the true class label of each example.
- `temperatures`: the grid of temperatures to try. Every temperature must be positive.

### Returns
- `Float64`: the temperature on the grid with the smallest average log loss.
"""
function fit_temperature(Z::Matrix{Float64}, labels::Vector{Int}; temperatures = 0.25:0.01:5.0)::Float64

    # TODO 1: set best_temperature = 1.0 and best_loss = Inf.
    # TODO 2: for each T in temperatures, compute loss = log_loss(softmax(Z ./ T), labels). When loss is
    # smaller than best_loss, set best_loss = loss and best_temperature = T.
    # TODO 3: return Float64(best_temperature).

    throw(ErrorException("Oooops! The `fit_temperature(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
end

"""
    minimum_expected_cost_decision(P::Matrix{Float64}, C::Matrix{Float64}) -> Vector{Int}

Choose the action with the smallest expected cost for each example. Entry `C[a, y]` of the cost
matrix is the cost of the action `a` when the true class is `y`, and the expected cost of the action
`a` for example `i` is entry `a` of `C * P[i, :]`.

### Arguments
- `P::Matrix{Float64}`: the class probabilities, one row per example.
- `C::Matrix{Float64}`: the cost matrix, one row per action and one column per class.

### Returns
- `Vector{Int}`: the action with the smallest expected cost for each example. When two actions tie,
  the function returns the action with the smaller row number.
"""
function minimum_expected_cost_decision(P::Matrix{Float64}, C::Matrix{Float64})::Vector{Int}

    # TODO 1: make the vector actions = zeros(Int, n), where n = size(P, 1).
    # TODO 2: for each example i, compute expected_cost = C * P[i, :], and set
    # actions[i] = argmin(expected_cost).
    # TODO 3: return actions.

    throw(ErrorException("Oooops! The `minimum_expected_cost_decision(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
end

end
