# ------------------------------------------------------------------------------------------------ #
# Diffusion.jl
#
# Score-based generative modeling with denoising score matching and annealed Langevin dynamics
# (Vincent, 2011; Song and Ermon, 2019), used by the L8c example and the L8d lab. The score network
# is a Flux chain. Every point is one column of a matrix.
#
# Functions:
#   noise_levels(σ_max, σ_min, L)                   the L noise levels, from σ_max down to σ_min
#   build_score_network(d; hidden)                  a network with the input [x; log σ] and d outputs
#   score(model, X, σ)                              the learned score s(x, σ), one column per point
#   dsm_loss(model, X, σ, ε)                        the denoising score matching loss
#   train_score_network!(model, X, σs; ...)         Adam steps on the loss, one noise level per point
#   annealed_langevin(model, X₀, σs; steps, ε)      Algorithm 1 of Song and Ermon (2019)
#   mixture_samples(n, means, s)                    points from a mixture of Gaussians (L8c example)
#   mixture_score(X, means, s, σ)                   the exact score of that mixture after adding noise
# ------------------------------------------------------------------------------------------------ #

"""
    noise_levels(σ_max::Float64, σ_min::Float64, L::Int) -> Vector{Float32}

Compute `L` noise levels that fall from `σ_max` to `σ_min` by the same ratio at each level, a
geometric sequence: `σᵢ = σ_max (σ_min/σ_max)^((i - 1)/(L - 1))` for `i = 1, …, L`.

### Arguments
- `σ_max::Float64`: the largest noise level, `σ₁`.
- `σ_min::Float64`: the smallest noise level, `σ_L`, a positive number below `σ_max`.
- `L::Int`: the number of noise levels, at least `2`.

### Returns
- `Vector{Float32}`: the noise levels, largest first.

### Throws
- `ArgumentError`: when `L < 2`, or when the levels are not `0 < σ_min < σ_max`.
"""
function noise_levels(σ_max::Float64, σ_min::Float64, L::Int)::Vector{Float32}

    # check the inputs -
    if L < 2
        throw(ArgumentError("the number of noise levels L must be at least 2; found $(L)"));
    end
    if σ_min <= 0.0 || σ_max <= σ_min
        throw(ArgumentError("the noise levels must satisfy 0 < σ_min < σ_max; found σ_min = $(σ_min), σ_max = $(σ_max)"));
    end

    # each level is the previous level times the same ratio -
    ratio = (σ_min / σ_max)^(1 / (L - 1));
    σs = zeros(Float32, L);
    for i ∈ 1:L
        σs[i] = Float32(σ_max * ratio^(i - 1));
    end
    return σs;
end

"""
    build_score_network(d::Int; hidden::Int = 128) -> Flux.Chain

Build a noise-conditional score network for points with `d` coordinates. The input of the network
is the point and the log of its noise level, `[x; log σ]`, with `d + 1` entries. Two hidden layers of
`hidden` nodes use the `swish` activation, and the output layer has `d` nodes and no activation.

### Arguments
- `d::Int`: the number of coordinates of each point.
- `hidden::Int = 128`: the number of nodes in each hidden layer.

### Returns
- `Flux.Chain`: the network, with random starting weights.
"""
function build_score_network(d::Int; hidden::Int = 128)::Flux.Chain

    return Chain(
        Dense(d + 1, hidden, swish),    # the point and log σ
        Dense(hidden, hidden, swish),
        Dense(hidden, d));              # one output for each coordinate
end

"""
    score(model, X::Matrix{Float32}, σ::Vector{Float32}) -> Matrix{Float32}

Compute the learned score `s(x, σ)` of each column `x` of `X` at the noise level of that column: the
network output for the input `[x; log σ]`, divided by `σ`.

### Arguments
- `model`: the score network, built with `build_score_network(...)`.
- `X::Matrix{Float32}`: the points, one column per point.
- `σ::Vector{Float32}`: the noise level of each point.

### Returns
- `Matrix{Float32}`: the learned score of each point, one column per point.
"""
function score(model, X::Matrix{Float32}, σ::Vector{Float32})::Matrix{Float32}

    # the network input: each point, with the log of its noise level as one more row -
    input = vcat(X, reshape(log.(σ), 1, :));

    # divide each output column by the noise level of its point -
    return model(input) ./ reshape(σ, 1, :);
end

"""
    dsm_loss(model, X::Matrix{Float32}, σ::Vector{Float32}, ε::Matrix{Float32}) -> Float32

Compute the denoising score matching loss of a batch of points. Each point `xᵢ` gets the noise
`σᵢ εᵢ`, and the loss is the mean over the points of `‖σᵢ s(xᵢ + σᵢ εᵢ, σᵢ) + εᵢ‖² / 2`. The loss is
smallest when `s(x̃, σ)` matches the score of the noisy data, whose regression target is `-ε/σ`.

### Arguments
- `model`: the score network, built with `build_score_network(...)`.
- `X::Matrix{Float32}`: the data points, one column per point.
- `σ::Vector{Float32}`: the noise level of each point.
- `ε::Matrix{Float32}`: standard Gaussian noise, the same size as `X`.

### Returns
- `Float32`: the loss.
"""
function dsm_loss(model, X::Matrix{Float32}, σ::Vector{Float32}, ε::Matrix{Float32})::Float32

    # add the noise σᵢ εᵢ to each point -
    σ_row = reshape(σ, 1, :);
    X̃ = X .+ σ_row .* ε;

    # the residual σᵢ s(x̃ᵢ, σᵢ) + εᵢ of each point -
    R = σ_row .* score(model, X̃, σ) .+ ε;

    # the mean over the points of ‖residual‖² / 2 -
    return sum(R .^ 2) / (2 * size(X, 2));
end

"""
    train_score_network!(model, X::Matrix{Float32}, σs::Vector{Float32}; steps::Int, batchsize::Int,
        η::Float64) -> Vector{Float32}

Train the score network by denoising score matching. Each step draws `batchsize` data points, one
noise level from `σs` for each point, and standard Gaussian noise. Then the step takes one Adam
step with the learning rate `η` on `dsm_loss(...)`. The function updates `model` in place.

### Arguments
- `model`: the score network, built with `build_score_network(...)`.
- `X::Matrix{Float32}`: the training data, one column per point.
- `σs::Vector{Float32}`: the noise levels, from `noise_levels(...)`.
- `steps::Int`: the number of Adam steps.
- `batchsize::Int`: the number of points in each step.
- `η::Float64`: the learning rate of Adam.

### Returns
- `Vector{Float32}`: the loss at each step.
"""
function train_score_network!(model, X::Matrix{Float32}, σs::Vector{Float32}; steps::Int, batchsize::Int,
    η::Float64)::Vector{Float32}

    # initialize -
    d = size(X, 1); # the number of coordinates
    n = size(X, 2); # the number of data points
    L = length(σs); # the number of noise levels
    opt_state = Flux.setup(Adam(η), model);
    loss_history = zeros(Float32, steps);

    for k ∈ 1:steps

        # a random batch of points, a random noise level for each point, and fresh noise -
        columns = rand(1:n, batchsize);
        Xb = X[:, columns];
        σb = σs[rand(1:L, batchsize)];
        εb = randn(Float32, d, batchsize);

        # one Adam step on the loss; the first gradient is the gradient with respect to the model -
        (loss, gradients) = Flux.withgradient(dsm_loss, model, Xb, σb, εb);
        Flux.update!(opt_state, model, gradients[1]);
        loss_history[k] = loss;
    end

    return loss_history;
end

"""
    annealed_langevin(model, X₀::Matrix{Float32}, σs::Vector{Float32}; steps::Int, ε::Float64) -> Matrix{Float32}

Draw samples with annealed Langevin dynamics (Song and Ermon, 2019, Algorithm 1). For each noise level
`σᵢ`, from the largest to the smallest, the function runs `steps` updates of the form
`x ← x + (αᵢ/2) s(x, σᵢ) + √αᵢ z`. The step size of the level is `αᵢ = ε σᵢ² / σ_L²`, where `σ_L` is the
smallest noise level, and `z` is standard Gaussian noise.

### Arguments
- `model`: the trained score network.
- `X₀::Matrix{Float32}`: the starting points, one column per sample; `X₀` is not changed.
- `σs::Vector{Float32}`: the noise levels, largest first.
- `steps::Int`: the number of updates at each noise level.
- `ε::Float64`: the step size at the smallest noise level.

### Returns
- `Matrix{Float32}`: the samples, one column per sample.
"""
function annealed_langevin(model, X₀::Matrix{Float32}, σs::Vector{Float32}; steps::Int, ε::Float64)::Matrix{Float32}

    # initialize -
    X = copy(X₀);
    d = size(X, 1); # the number of coordinates
    n = size(X, 2); # the number of samples
    σ_L = σs[end]; # the smallest noise level

    # from the largest noise level to the smallest -
    for i ∈ eachindex(σs)
        α = Float32(ε * σs[i]^2 / σ_L^2); # the step size at this level
        σ = fill(σs[i], n); # every sample at this noise level
        for t ∈ 1:steps
            Z = randn(Float32, d, n); # standard Gaussian noise
            X = X .+ (α / 2) .* score(model, X, σ) .+ sqrt(α) .* Z;
        end
    end

    return X;
end

"""
    mixture_samples(n::Int, means::Matrix{Float32}, s::Float32) -> Matrix{Float32}

Draw `n` points from a mixture of Gaussians with equal weights. Each component has its mean in one
column of `means` and the standard deviation `s` in every coordinate.

### Arguments
- `n::Int`: the number of points.
- `means::Matrix{Float32}`: the component means, one column per component.
- `s::Float32`: the standard deviation of each component.

### Returns
- `Matrix{Float32}`: the points, one column per point.
"""
function mixture_samples(n::Int, means::Matrix{Float32}, s::Float32)::Matrix{Float32}

    # initialize -
    d = size(means, 1); # the number of coordinates
    K = size(means, 2); # the number of components
    X = zeros(Float32, d, n);

    # pick a component with equal weights, then draw the point around its mean -
    for j ∈ 1:n
        c = rand(1:K);
        X[:, j] = means[:, c] .+ s .* randn(Float32, d);
    end

    return X;
end

"""
    mixture_score(X::Matrix{Float32}, means::Matrix{Float32}, s::Float32, σ::Float32) -> Matrix{Float32}

Compute the exact score of a mixture of Gaussians with equal weights after adding Gaussian noise of
standard deviation `σ`. The noisy mixture has components with the variance `v = s² + σ²`, and its
score at `x` is `Σ_c w_c(x) (μ_c - x) / v`, where `w_c(x)` is the probability that `x` came from
component `c`.

### Arguments
- `X::Matrix{Float32}`: the points, one column per point.
- `means::Matrix{Float32}`: the component means, one column per component.
- `s::Float32`: the standard deviation of each component before adding noise.
- `σ::Float32`: the standard deviation of the added noise.

### Returns
- `Matrix{Float32}`: the exact score of each point, one column per point.
"""
function mixture_score(X::Matrix{Float32}, means::Matrix{Float32}, s::Float32, σ::Float32)::Matrix{Float32}

    # initialize -
    d = size(X, 1); # the number of coordinates
    n = size(X, 2); # the number of points
    K = size(means, 2); # the number of components
    v = s^2 + σ^2; # the variance of each component after adding noise
    S = zeros(Float32, d, n);

    for j ∈ 1:n

        # the log weight of each component at the point -
        log_weights = zeros(Float32, K);
        for c ∈ 1:K
            log_weights[c] = -sum((X[:, j] .- means[:, c]) .^ 2) / (2 * v);
        end

        # shift the largest log weight to zero before taking the exponentials, then normalize -
        weights = exp.(log_weights .- maximum(log_weights));
        weights = weights ./ sum(weights);

        # the score: the weighted pull toward each mean -
        for c ∈ 1:K
            S[:, j] .+= weights[c] .* (means[:, c] .- X[:, j]) ./ v;
        end
    end

    return S;
end
