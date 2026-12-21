# ------------------------------------------------------------------------------------------------ #
# Softmax.jl
#
# Softmax (multinomial logistic) regression for K classes, used in CHEME 5820 week 3: the L3a
# lecture and example, the L3b lab, the L3c calibration example, and the L3d lab. The model type,
# MySoftmaxRegressionClassificationModel, is defined in Types.jl.
#
# The classes are labeled 1 to K. For a feature vector x with d entries, the model's score (logit)
# for class j is zⱼ = W[j, 1:d]ᵀx + W[j, d + 1], and the probability of class j is the softmax
# exp(zⱼ / T) / Σₖ exp(zₖ / T), where T is the temperature (T = 1 unless we set it).
#
# Public functions:
#   build(MySoftmaxRegressionClassificationModel, data)  a model with every parameter at zero
#   learn(X, labels, model)                               fits W by minibatch stochastic gradient descent
#   logits(X, model)                                      the n × K matrix of scores
#   classify(X, model; temperature)                       the n × K matrix of class probabilities
#
# Private functions:
#   _softmax_row!(p, z)                                   the softmax of one score vector, in place
#
# learn(...) shuffles the examples with its own random number generator, Xoshiro(model.seed), so the
# same seed gives the same model on every computer.
# ------------------------------------------------------------------------------------------------ #

# --- PRIVATE API BELOW HERE -------------------------------------------------------------------------------------- #
"""
    _softmax_row!(p::AbstractVector{Float64}, z::AbstractVector{Float64}) -> AbstractVector{Float64}

Write the softmax of the score vector `z` into `p`. We subtract the largest score before taking
the exponentials, so that no exponential overflows; the shift does not change the result.
"""
function _softmax_row!(p::AbstractVector{Float64}, z::AbstractVector{Float64})::AbstractVector{Float64}

    # shift the scores so that the largest is zero -
    largest = maximum(z);
    total = 0.0;
    for j ∈ eachindex(z)
        p[j] = exp(z[j] - largest);
        total += p[j];
    end

    # normalize, so that the probabilities add up to 1 -
    for j ∈ eachindex(p)
        p[j] = p[j] / total;
    end
    return p;
end
# --- PRIVATE API ABOVE HERE -------------------------------------------------------------------------------------- #

# --- PUBLIC API BELOW HERE --------------------------------------------------------------------------------------- #
"""
    build(modeltype::Type{MySoftmaxRegressionClassificationModel}, data::NamedTuple) -> MySoftmaxRegressionClassificationModel

Build a softmax regression model with every parameter at zero, so that every class starts with
the probability `1/K`.

### Arguments
- `modeltype::Type{MySoftmaxRegressionClassificationModel}`: the type to build.
- `data::NamedTuple`: the keys `number_of_features` (`d`), `number_of_classes` (`K`),
  `learning_rate`, `λ` (the L2 regularization weight), `maxiter` (the number of passes through the
  training data), `batchsize`, and `seed` (the seed of the shuffling random number generator).

### Returns
- `MySoftmaxRegressionClassificationModel`: the model, with `W = zeros(K, d + 1)`.

### Example
```julia
model = build(MySoftmaxRegressionClassificationModel, (number_of_features = 2, number_of_classes = 3,
    learning_rate = 0.1, λ = 0.0, maxiter = 50, batchsize = 16, seed = 1234));
```
"""
function build(modeltype::Type{MySoftmaxRegressionClassificationModel},
    data::NamedTuple)::MySoftmaxRegressionClassificationModel

    # build an empty model, then fill in its fields -
    model = modeltype();
    model.W = zeros(Float64, data.number_of_classes, data.number_of_features + 1);
    model.learning_rate = data.learning_rate;
    model.λ = data.λ;
    model.maxiter = data.maxiter;
    model.batchsize = data.batchsize;
    model.seed = data.seed;

    # return the populated model -
    return model;
end

"""
    learn(X::Matrix{Float64}, labels::Vector{Int}, model::MySoftmaxRegressionClassificationModel) -> MySoftmaxRegressionClassificationModel

Fit the parameters `W` by minibatch stochastic gradient descent on the average cross-entropy loss.
Each pass through the data shuffles the examples with `Xoshiro(model.seed)` and splits them into
minibatches of `model.batchsize` examples. For each minibatch `B`, the gradient is

`G = (1/|B|) Σᵢ (pᵢ − eᵧᵢ) x̂ᵢᵀ + λ⋅W`, with the `λ⋅W` term left off the bias column,

where `x̂ᵢ` is the feature vector with a `1` added for the bias, `pᵢ` holds the class probabilities,
and `eᵧᵢ` is the one-hot vector of the label. The update is `W ← W − learning_rate⋅G`.

### Arguments
- `X::Matrix{Float64}`: the training features, one example per row.
- `labels::Vector{Int}`: the class of each example, from `1` to `K`.
- `model::MySoftmaxRegressionClassificationModel`: the model, built with `build(...)`.

### Returns
- The same `model`, with its field `W` replaced by the learned parameters.

### Throws
- `ArgumentError`: when a label is outside `1` to `K`, or when `X` and `labels` have different
  numbers of examples.
"""
function learn(X::Matrix{Float64}, labels::Vector{Int}, model::MySoftmaxRegressionClassificationModel)::MySoftmaxRegressionClassificationModel

    # check the inputs -
    number_of_examples = size(X, 1);
    number_of_features = size(X, 2);
    K = size(model.W, 1);
    if length(labels) != number_of_examples
        throw(ArgumentError("X has $(number_of_examples) examples but labels has $(length(labels))"));
    end
    for label ∈ labels
        if label < 1 || label > K
            throw(ArgumentError("every label must be from 1 to $(K); found $(label)"));
        end
    end

    # add a column of ones for the bias -
    X̂ = hcat(X, ones(number_of_examples));
    W = copy(model.W);
    rng = Xoshiro(model.seed);
    p = zeros(K);
    z = zeros(K);

    # passes through the training data -
    for pass ∈ 1:model.maxiter
        order = random_order(rng, number_of_examples);
        for start ∈ 1:model.batchsize:number_of_examples
            batch = order[start:min(start + model.batchsize - 1, number_of_examples)];

            # the average cross-entropy gradient over the minibatch -
            G = zeros(K, number_of_features + 1);
            for i ∈ batch
                x̂ = X̂[i, :];
                z .= W * x̂;
                _softmax_row!(p, z);
                p[labels[i]] -= 1.0; # p − e_y
                G .+= p * x̂';
            end
            G ./= length(batch);

            # the L2 penalty on every column except the bias column -
            for j ∈ 1:number_of_features
                for k ∈ 1:K
                    G[k, j] += model.λ * W[k, j];
                end
            end

            # take the gradient step -
            W .-= model.learning_rate .* G;
        end
    end

    # store the learned parameters -
    model.W = W;
    return model;
end

"""
    logits(X::Matrix{Float64}, model::MySoftmaxRegressionClassificationModel) -> Matrix{Float64}

Compute the score (logit) of every class for every example, `zᵢⱼ = W[j, 1:d]ᵀxᵢ + W[j, d + 1]`.

### Returns
- `Matrix{Float64}`: an `n × K` matrix, one row per example and one column per class.
"""
function logits(X::Matrix{Float64}, model::MySoftmaxRegressionClassificationModel)::Matrix{Float64}

    # add a column of ones for the bias, then multiply by Wᵀ -
    X̂ = hcat(X, ones(size(X, 1)));
    return X̂ * transpose(model.W);
end

"""
    classify(X::Matrix{Float64}, model::MySoftmaxRegressionClassificationModel;
        temperature::Float64 = 1.0) -> Matrix{Float64}

Compute the probability of every class for every example: the softmax of the logits divided by the
temperature `T`. A temperature above `1` flattens the probabilities toward `1/K`, and a temperature
below `1` sharpens them. The temperature never changes which class has the largest probability.

### Arguments
- `X::Matrix{Float64}`: the features, one example per row.
- `model::MySoftmaxRegressionClassificationModel`: the trained model.
- `temperature::Float64 = 1.0`: the temperature `T`, a positive number.

### Returns
- `Matrix{Float64}`: an `n × K` matrix; each row holds the class probabilities of one example and
  adds up to 1.

### Throws
- `ArgumentError`: when `temperature` is not positive.
"""
function classify(X::Matrix{Float64}, model::MySoftmaxRegressionClassificationModel;
    temperature::Float64 = 1.0)::Matrix{Float64}

    # check the temperature -
    if temperature <= 0.0
        throw(ArgumentError("the temperature must be positive; found $(temperature)"));
    end

    # the softmax of each row of logits, divided by the temperature -
    Z = logits(X, model) ./ temperature;
    P = similar(Z);
    for i ∈ 1:size(Z, 1)
        _softmax_row!(view(P, i, :), Z[i, :]);
    end
    return P;
end
# --- PUBLIC API ABOVE HERE --------------------------------------------------------------------------------------- #
