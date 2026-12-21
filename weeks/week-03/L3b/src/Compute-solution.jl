# Reference solution for the L3b softmax lab. Compare it with your own src/Compute.jl.
# The validation suite loads this file in place of src/Compute.jl.
const L3B_REFERENCE_SOLUTION = true # tells Include.jl to skip src/Compute.jl

module L3bSoftmax

using Random # Xoshiro, a seeded random number generator
using VLDataScienceMachineLearningPackage: random_order # the random order of the examples

"""
    softmax(z::Vector{Float64}) -> Vector{Float64}

Compute the softmax of the score vector `z`: entry `j` is `exp(zⱼ) / Σₖ exp(zₖ)`. The function
subtracts the largest score from every score before it takes the exponentials, so that no
exponential overflows. The subtraction does not change the result.

### Arguments
- `z::Vector{Float64}`: the scores of the `K` classes.

### Returns
- `Vector{Float64}`: the `K` class probabilities, which are positive and add up to one.
"""
function softmax(z::Vector{Float64})::Vector{Float64}

    # subtract the largest score, so that no exponential overflows -
    shifted = z .- maximum(z);

    # take the exponentials, and divide each one by their sum -
    numerators = exp.(shifted);
    return numerators ./ sum(numerators);
end

"""
    cross_entropy_loss(X::Matrix{Float64}, labels::Vector{Int}, W::Matrix{Float64}, λ::Float64) -> Float64

Compute the average cross-entropy loss of the softmax model with the parameter matrix `W`, plus the
L2 penalty `(λ/2)` times the sum of the squared weights. The penalty leaves out the last column of
`W`, which holds the biases.

### Arguments
- `X::Matrix{Float64}`: the features, one example per row. The last column holds ones, for the bias.
- `labels::Vector{Int}`: the class of each example, from `1` to `K`.
- `W::Matrix{Float64}`: the `K × d` parameter matrix, one row per class, where `d = size(X, 2)`.
- `λ::Float64`: the weight of the L2 penalty.

### Returns
- `Float64`: the average of `-log pᵢ,yᵢ` over the examples, plus the penalty.
"""
function cross_entropy_loss(X::Matrix{Float64}, labels::Vector{Int}, W::Matrix{Float64}, λ::Float64)::Float64

    # initialize -
    n = size(X, 1); # number of examples
    number_of_weights = size(X, 2) - 1; # the last column of X holds the ones for the bias
    K = size(W, 1); # number of classes
    total = 0.0; # the sum of the losses of the examples

    # add the negative log probability of the true class of each example -
    for i ∈ 1:n
        p = softmax(W * X[i, :]); # the class probabilities of example i
        total = total - log(p[labels[i]]);
    end

    # add up the squared weights, leaving out the bias column -
    penalty = 0.0;
    for k ∈ 1:K
        for j ∈ 1:number_of_weights
            penalty = penalty + W[k, j]^2;
        end
    end

    return total / n + (λ / 2) * penalty;
end

"""
    softmax_gradient(X::Matrix{Float64}, labels::Vector{Int}, W::Matrix{Float64}, λ::Float64) -> Matrix{Float64}

Compute the gradient of `cross_entropy_loss(X, labels, W, λ)` with respect to `W`:
`(1/n) Σᵢ (pᵢ - eᵢ) x̂ᵢᵀ + λ⋅W`, with the `λ⋅W` term left off the bias column. Here `x̂ᵢ` is row `i`
of `X`, `pᵢ` holds the class probabilities of example `i`, and `eᵢ` is the one-hot vector of its label.

### Arguments
- `X::Matrix{Float64}`: the features, one example per row. The last column holds ones, for the bias.
- `labels::Vector{Int}`: the class of each example, from `1` to `K`.
- `W::Matrix{Float64}`: the `K × d` parameter matrix, one row per class.
- `λ::Float64`: the weight of the L2 penalty.

### Returns
- `Matrix{Float64}`: the `K × d` gradient.
"""
function softmax_gradient(X::Matrix{Float64}, labels::Vector{Int}, W::Matrix{Float64}, λ::Float64)::Matrix{Float64}

    # initialize -
    n = size(X, 1); # number of examples
    number_of_weights = size(X, 2) - 1; # the last column of X holds the ones for the bias
    K = size(W, 1); # number of classes
    G = zeros(K, size(X, 2)); # the gradient, one row per class

    # add the error in the probabilities times the features of each example -
    for i ∈ 1:n
        x = X[i, :]; # the features of example i, with a 1 for the bias
        p = softmax(W * x); # the class probabilities of example i
        e = zeros(K); # the one-hot vector of the label of example i
        e[labels[i]] = 1.0;
        G = G + (p - e) * transpose(x); # the outer product (p - e) x̂ᵀ
    end
    G = G ./ n;

    # add the gradient of the penalty, leaving out the bias column -
    for k ∈ 1:K
        for j ∈ 1:number_of_weights
            G[k, j] = G[k, j] + λ * W[k, j];
        end
    end

    return G;
end

"""
    train_softmax(X::Matrix{Float64}, labels::Vector{Int}, number_of_classes::Int;
        learning_rate::Float64 = 0.1, λ::Float64 = 0.0, passes::Int = 20, batchsize::Int = 32,
        seed::Int = 1) -> Matrix{Float64}

Train a softmax regression model by minibatch stochastic gradient descent, starting from `W = 0`.
Each pass puts the examples in a random order, splits the order into minibatches of `batchsize`
examples, and takes the step `W ← W - learning_rate⋅G` for each minibatch, where `G` is
`softmax_gradient(...)` on the minibatch. The random order comes from `Xoshiro(seed)`, so that every
laptop gets the same parameters.

### Arguments
- `X::Matrix{Float64}`: the training features, one example per row, with a last column of ones.
- `labels::Vector{Int}`: the class of each example, from `1` to `number_of_classes`.
- `number_of_classes::Int`: the number of classes `K`.
- `learning_rate::Float64 = 0.1`: the step size of each update.
- `λ::Float64 = 0.0`: the weight of the L2 penalty.
- `passes::Int = 20`: the number of passes through the training examples.
- `batchsize::Int = 32`: the number of examples in each minibatch.
- `seed::Int = 1`: the seed of the random number generator that orders the examples.

### Returns
- `Matrix{Float64}`: the learned `K × d` parameter matrix.
"""
function train_softmax(X::Matrix{Float64}, labels::Vector{Int}, number_of_classes::Int;
    learning_rate::Float64 = 0.1, λ::Float64 = 0.0, passes::Int = 20, batchsize::Int = 32,
    seed::Int = 1)::Matrix{Float64}

    # initialize -
    n = size(X, 1); # number of training examples
    W = zeros(number_of_classes, size(X, 2)); # every class starts with the probability 1/K
    rng = Xoshiro(seed); # the random number generator that orders the examples

    # passes through the training examples -
    for pass ∈ 1:passes
        order = random_order(rng, n); # a random order of the examples
        for start ∈ 1:batchsize:n
            stop = min(start + batchsize - 1, n); # the last minibatch can be smaller
            batch = order[start:stop]; # the examples of this minibatch
            G = softmax_gradient(X[batch, :], labels[batch], W, λ);
            W = W - learning_rate * G;
        end
    end

    return W;
end

end
