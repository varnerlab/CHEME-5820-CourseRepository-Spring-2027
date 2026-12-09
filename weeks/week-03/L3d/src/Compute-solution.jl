# Reference solution for the L3d lab. The validation suite loads this file before the notebook.
const L3D_REFERENCE_SOLUTION = true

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

    # initialize -
    n = length(confidence); # number of examples
    B = number_of_bins;
    lower = collect(0:(B - 1)) ./ B; # the lower edge of each bin
    upper = collect(1:B) ./ B; # the upper edge of each bin
    count = zeros(Int, B); # examples in each bin
    total_confidence = zeros(B); # the sum of the confidences in each bin
    total_correct = zeros(B); # correct predictions in each bin

    # put each example in its bin -
    for i ∈ 1:n
        b = 1; # an example with a confidence of 0 goes in the first bin
        for j ∈ 1:B
            if confidence[i] > lower[j] && confidence[i] <= upper[j]
                b = j;
            end
        end
        count[b] = count[b] + 1;
        total_confidence[b] = total_confidence[b] + confidence[i];
        if correct[i] == true
            total_correct[b] = total_correct[b] + 1;
        end
    end

    # the mean confidence and the accuracy of each bin; NaN marks an empty bin -
    mean_confidence = fill(NaN, B);
    accuracy = fill(NaN, B);
    for b ∈ 1:B
        if count[b] > 0
            mean_confidence[b] = total_confidence[b] / count[b];
            accuracy[b] = total_correct[b] / count[b];
        end
    end

    return DataFrame(lower = lower, upper = upper, count = count, mean_confidence = mean_confidence,
        accuracy = accuracy);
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

    # initialize -
    table = reliability_table(confidence, correct; number_of_bins = number_of_bins);
    n = length(confidence); # number of examples
    ece = 0.0;

    # add the weighted gap of each nonempty bin -
    for b ∈ 1:size(table, 1)
        if table.count[b] > 0
            gap = abs(table.accuracy[b] - table.mean_confidence[b]);
            ece = ece + (table.count[b] / n) * gap;
        end
    end

    return ece;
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

    # initialize -
    n = size(P, 1); # number of examples
    total = 0.0;

    # add the log loss of each example -
    for i ∈ 1:n
        total = total - log(max(P[i, labels[i]], 1e-12));
    end

    return total / n;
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

    # initialize -
    (n, K) = size(P); # number of examples and number of classes
    total = 0.0;

    # add the squared distance between each row and its one-hot vector -
    for i ∈ 1:n
        e = zeros(K); # the one-hot vector of the true class
        e[labels[i]] = 1.0;
        total = total + sum((P[i, :] .- e) .^ 2);
    end

    return total / n;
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

    # initialize -
    best_temperature = 1.0;
    best_loss = Inf;

    # compute the log loss at each temperature, and keep the smallest -
    for T ∈ temperatures
        loss = log_loss(softmax(Z ./ T), labels);
        if loss < best_loss
            best_loss = loss;
            best_temperature = T;
        end
    end

    return Float64(best_temperature);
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

    # initialize -
    n = size(P, 1); # number of examples
    actions = zeros(Int, n);

    # the expected cost of every action, and the action with the smallest one -
    for i ∈ 1:n
        expected_cost = C * P[i, :];
        actions[i] = argmin(expected_cost);
    end

    return actions;
end

end
