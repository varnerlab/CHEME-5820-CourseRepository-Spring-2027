# Student code for the L3b softmax lab. Complete the TODO steps in the three functions
# softmax(...), cross_entropy_loss(...), and softmax_gradient(...). The function train_softmax(...)
# is complete, and it calls your softmax_gradient(...). Save this file, then rerun the setup cell of
# the notebook to load your changes. The test cells of Task 2 check your functions.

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

    # TODO 1: subtract the largest score from every score, shifted = z .- maximum(z), so that no
    # exponential overflows.
    # TODO 2: take the exponentials, numerators = exp.(shifted), and return numerators ./ sum(numerators).

    throw(ErrorException("Oooops! The `softmax(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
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

    # TODO 1: set n to the number of examples (rows of X), K to the number of classes (rows of W),
    # and number_of_weights = size(X, 2) - 1, because the last column of X holds the ones for the bias.
    # TODO 2: set total = 0.0. For each example i, compute p = softmax(W * X[i, :]) and add
    # -log(p[labels[i]]) to total.
    # TODO 3: set penalty to the sum of W[k, j]^2 over every class k and every column j from 1 to
    # number_of_weights, which leaves out the bias column. Return total / n + (λ / 2) * penalty.

    throw(ErrorException("Oooops! The `cross_entropy_loss(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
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

    # TODO 1: set n, K, and number_of_weights as in cross_entropy_loss(...), and G to a K × size(X, 2)
    # matrix of zeros.
    # TODO 2: for each example i, set x = X[i, :] and p = softmax(W * x). Build the one-hot vector e of
    # length K, with e[labels[i]] = 1.0, and add the outer product (p - e) * transpose(x) to G.
    # TODO 3: divide G by n. Then add λ * W[k, j] to G[k, j] for every class k and every column j from
    # 1 to number_of_weights, which leaves out the bias column. Return G.

    throw(ErrorException("Oooops! The `softmax_gradient(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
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
