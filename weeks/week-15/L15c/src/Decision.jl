# Decision.jl
#
# The decision model of the L15c example. A frozen reader has turned each log entry into a vector, and
# one small head per question turns the vector into a probability for each option.

"""
    struct MyDecisionHeads

One linear head per question.

### Fields
- `heads::Vector{Dense}`: head `q` maps the vector of a log entry to one score per option of question `q`.
"""
struct MyDecisionHeads{T}
    heads::T
end
Flux.@layer MyDecisionHeads

"""
    split_entries(rng::AbstractRNG, entries::DataFrame; training::Int = 336, calibration::Int = 60) -> NamedTuple

Split the log entries into four sets. The entries with familiar wording are divided at random into a
training set, a calibration set, and a test set. The entries with new wording form a second test set.

### Arguments
- `rng::AbstractRNG`: the random number generator.
- `entries::DataFrame`: the log entries, with a `wording` column.
- `training::Int`: the number of training entries.
- `calibration::Int`: the number of calibration entries.

### Returns
- `NamedTuple` with the row numbers of each set: `train`, `calibration`, `familiar`, and `new`.
"""
function split_entries(rng::AbstractRNG, entries::DataFrame; training::Int = 336, calibration::Int = 60)::NamedTuple
    familiar = findall(==("familiar"), entries.wording);
    familiar = familiar[random_order(rng, length(familiar))];
    return (
        train = familiar[1:training],
        calibration = familiar[(training + 1):(training + calibration)],
        familiar = familiar[(training + calibration + 1):end],
        new = findall(==("new"), entries.wording)
    )
end

"""
    standardize(X::Matrix{Float32}, train::Vector{Int}) -> Matrix{Float32}

Shift and scale each row of `X` so that it has mean zero and standard deviation one over the training entries.

### Arguments
- `X::Matrix{Float32}`: the vectors of a reader, one column per log entry.
- `train::Vector{Int}`: the columns of the training entries.

### Returns
- `Matrix{Float32}`: the scaled vectors.
"""
function standardize(X::Matrix{Float32}, train::Vector{Int})::Matrix{Float32}
    center = mean(X[:, train]; dims = 2);
    scale = std(X[:, train]; dims = 2) .+ 1.0f-3; # the small number avoids a division by zero
    return (X .- center) ./ scale
end

"""
    decision_loss(model::MyDecisionHeads, X::Matrix{Float32}, targets::Vector, decay::Float32) -> Float32

The log loss plus the Brier score, summed over the questions, plus a penalty on large weights.

### Arguments
- `model::MyDecisionHeads`: the heads to train.
- `X::Matrix{Float32}`: the vectors of the entries, one per column.
- `targets::Vector`: for each question, the true options as a one-hot matrix, one column per entry.
- `decay::Float32`: the weight of the penalty.

### Returns
- `Float32`: the loss.
"""
function decision_loss(model::MyDecisionHeads, X::Matrix{Float32}, targets::Vector, decay::Float32)
    N = size(X, 2);
    loss = 0.0f0;
    for q ∈ eachindex(targets)
        scores = model.heads[q](X); # one row per option
        log_loss = -sum(targets[q] .* logsoftmax(scores; dims = 1)) / N;
        brier = sum(abs2, softmax(scores; dims = 1) .- targets[q]) / N;
        penalty = decay * sum(abs2, model.heads[q].weight);
        loss += log_loss + brier + penalty;
    end
    return loss
end

"""
    train_heads(X::Matrix{Float32}, answers::Matrix{Int}, number_of_options::Vector{Int};
        decay::Float32 = 0.01f0, iterations::Int = 300, learning_rate::Float64 = 0.01) -> MyDecisionHeads

Train one head per question on the vectors of a frozen reader, with Adam on all entries at once. The
heads start from zero, so training has no random numbers.

### Arguments
- `X::Matrix{Float32}`: the vectors of the training entries, one per column.
- `answers::Matrix{Int}`: the true options, one row per question and one column per entry.
- `number_of_options::Vector{Int}`: the number of options of each question.
- `decay::Float32`: the weight of the penalty on large weights.
- `iterations::Int`: the number of gradient steps.
- `learning_rate::Float64`: the learning rate.

### Returns
- `MyDecisionHeads`: the trained heads.
"""
function train_heads(X::Matrix{Float32}, answers::Matrix{Int}, number_of_options::Vector{Int};
    decay::Float32 = 0.01f0, iterations::Int = 300, learning_rate::Float64 = 0.01)::MyDecisionHeads

    # initialize -
    model = MyDecisionHeads([Dense(size(X, 1) => K; init = zeros32) for K ∈ number_of_options]);
    targets = [Float32.(onehotbatch(answers[q, :], 1:number_of_options[q])) for q ∈ eachindex(number_of_options)];
    optimizer = Flux.setup(Adam(learning_rate), model);

    # main loop -
    for _ ∈ 1:iterations
        (_, gradients) = Flux.withgradient(decision_loss, model, X, targets, decay);
        Flux.update!(optimizer, model, gradients[1]);
    end
    return model
end

"""
    answer(model::MyDecisionHeads, X::Matrix{Float32}, q::Int; β::Float64 = 1.0) -> Matrix{Float64}

The probability of each option of question `q`.

### Arguments
- `model::MyDecisionHeads`: the trained heads.
- `X::Matrix{Float32}`: the vectors of the entries, one per column.
- `q::Int`: the number of the question.
- `β::Float64`: the inverse temperature. Values below one make the answers less confident.

### Returns
- `Matrix{Float64}`: the probabilities, one row per option and one column per entry.
"""
function answer(model::MyDecisionHeads, X::Matrix{Float32}, q::Int; β::Float64 = 1.0)::Matrix{Float64}
    return softmax(β .* Float64.(model.heads[q](X)); dims = 1)
end

"""
    score_answers(P::Matrix{Float64}, answers::Vector{Int}) -> NamedTuple

Score the answers to one question.

### Arguments
- `P::Matrix{Float64}`: the probabilities, one row per option and one column per entry.
- `answers::Vector{Int}`: the true option of each entry.

### Returns
- `NamedTuple` with the fields:
  - `accuracy::Float64`: the fraction of entries whose most probable option is the true one.
  - `confidence::Float64`: the mean probability of the most probable option.
  - `log_loss::Float64`: the mean of the negative logarithm of the probability of the true option.
"""
function score_answers(P::Matrix{Float64}, answers::Vector{Int})::NamedTuple

    # initialize -
    N = length(answers);
    correct = 0;
    confidence = 0.0;
    log_loss = 0.0;

    # add up the scores of the entries -
    for i ∈ 1:N
        best = argmax(P[:, i]);
        if best == answers[i]
            correct += 1;
        end
        confidence += P[best, i] / N;
        log_loss -= log(P[answers[i], i]) / N;
    end
    return (accuracy = correct / N, confidence = confidence, log_loss = log_loss)
end

"""
    log_loss_from_scores(scores::Matrix{Float64}, answers::Vector{Int}, β::Float64) -> Float64

The mean log loss at the inverse temperature `β`, computed from the scores of the options. For an entry
with the true option `y` and the scores `z`, the log loss is

    log(1 + Σ exp(β (z[k] − z[y])))

where the sum runs over the other options `k`. When the head is almost certain and correct, the
probability of the true option rounds to one, and its logarithm rounds to zero. This formula keeps the
small loss that remains.

### Arguments
- `scores::Matrix{Float64}`: the scores, one row per option and one column per entry.
- `answers::Vector{Int}`: the true option of each entry.
- `β::Float64`: the inverse temperature.

### Returns
- `Float64`: the mean log loss.
"""
function log_loss_from_scores(scores::Matrix{Float64}, answers::Vector{Int}, β::Float64)::Float64

    # initialize -
    N = length(answers);
    log_loss = 0.0;

    # compare the score of each other option with the score of the true option -
    for i ∈ 1:N
        y = answers[i];
        total = 0.0;
        for k ∈ axes(scores, 1)
            if k != y
                total += exp(β * (scores[k, i] - scores[y, i]));
            end
        end
        log_loss += log1p(total) / N; # log1p(x) is log(1 + x), and is accurate for a tiny x
    end
    return log_loss
end

"""
    fit_inverse_temperature(model::MyDecisionHeads, X::Matrix{Float32}, answers::Vector{Int}, q::Int) -> Float64

Find the inverse temperature with the lowest log loss for question `q`, by trying 200 values between
`0.05` and `20`. When the true option of every calibration entry has the highest score, a larger inverse
temperature always lowers the loss, and the best value is the largest one, `20`.

### Arguments
- `model::MyDecisionHeads`: the trained heads.
- `X::Matrix{Float32}`: the vectors of the calibration entries, one per column.
- `answers::Vector{Int}`: the true option of each calibration entry.
- `q::Int`: the number of the question.

### Returns
- `Float64`: the best inverse temperature.
"""
function fit_inverse_temperature(model::MyDecisionHeads, X::Matrix{Float32}, answers::Vector{Int}, q::Int)::Float64

    # initialize -
    scores = Float64.(model.heads[q](X)); # the scores do not depend on β
    best_β = 1.0;
    best_loss = Inf;

    # keep the value of β with the lowest loss -
    for β ∈ exp.(range(log(0.05), log(20.0), length = 200))
        loss = log_loss_from_scores(scores, answers, β);
        if loss < best_loss
            best_loss = loss;
            best_β = β;
        end
    end
    return best_β
end
