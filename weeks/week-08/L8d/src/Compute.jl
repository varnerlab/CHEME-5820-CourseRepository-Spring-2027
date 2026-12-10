# Student code for the L8d lab. Complete the TODO steps in the three functions dsm_loss(...),
# annealed_langevin(...), and nearest_memory_similarity(...). The functions noise_levels(...),
# build_score_network(...), score(...), and train_score_network!(...) are complete, and
# train_score_network!(...) calls your dsm_loss(...). Save this file, then rerun the setup cell of
# the notebook to load your changes. The test cells of the notebook check your functions.

module L8dDiffusion

using Flux
using LinearAlgebra
using Statistics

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

Build a noise-conditional score network for images with `d` pixels. The input of the network is the
noisy image and the log of its noise level, `[x; log σ]`, with `d + 1` entries. Two hidden layers of
`hidden` nodes use the `swish` activation, and the output layer has `d` nodes and no activation.

### Arguments
- `d::Int`: the number of pixels of each image.
- `hidden::Int = 128`: the number of nodes in each hidden layer.

### Returns
- `Flux.Chain`: the network, with random starting weights.
"""
function build_score_network(d::Int; hidden::Int = 128)::Flux.Chain

    return Chain(
        Dense(d + 1, hidden, swish),    # the noisy image and log σ
        Dense(hidden, hidden, swish),
        Dense(hidden, d));              # one output for each pixel
end

"""
    score(model, X::Matrix{Float32}, σ::Vector{Float32}) -> Matrix{Float32}

Compute the learned score `s(x, σ)` of each column `x` of `X` at the noise level of that column. The
network output for the input `[x; log σ]`, passed through the sigmoid function, is a denoised image
`D(x, σ)` with every pixel between `0` and `1`. The function turns the denoised image into a score
with the denoising formula of the L8c lecture, `s(x, σ) = (D(x, σ) - x) / σ²`.

### Arguments
- `model`: the score network, built with `build_score_network(...)`.
- `X::Matrix{Float32}`: the noisy images, one column per image.
- `σ::Vector{Float32}`: the noise level of each image.

### Returns
- `Matrix{Float32}`: the learned score of each image, one column per image.
"""
function score(model, X::Matrix{Float32}, σ::Vector{Float32})::Matrix{Float32}

    # the network input: each image, with the log of its noise level as one more row -
    input = vcat(X, reshape(log.(σ), 1, :));

    # the denoised images, with every pixel between 0 and 1 -
    D = sigmoid.(model(input));

    # the denoising formula: the score points from each image toward its denoised image -
    σ_row = reshape(σ, 1, :);
    return (D .- X) ./ (σ_row .^ 2);
end

"""
    dsm_loss(model, X::Matrix{Float32}, σ::Vector{Float32}, ε::Matrix{Float32}) -> Float32

Compute the denoising score matching loss of a batch of images. Each image `xᵢ` gets the noise
`σᵢ εᵢ`, and the loss is the mean over the images of `‖σᵢ s(xᵢ + σᵢ εᵢ, σᵢ) + εᵢ‖² / 2`.

### Arguments
- `model`: the score network, built with `build_score_network(...)`.
- `X::Matrix{Float32}`: the clean images, one column per image.
- `σ::Vector{Float32}`: the noise level of each image.
- `ε::Matrix{Float32}`: standard Gaussian noise, the same size as `X`.

### Returns
- `Float32`: the loss.
"""
function dsm_loss(model, X::Matrix{Float32}, σ::Vector{Float32}, ε::Matrix{Float32})::Float32

    # TODO 1: reshape the noise levels into one row, σ_row = reshape(σ, 1, :), so that column i of a
    # matrix is multiplied by σ[i].
    # TODO 2: add the noise to each image, X̃ = X .+ σ_row .* ε.
    # TODO 3: compute the residual of each image, R = σ_row .* score(model, X̃, σ) .+ ε.
    # TODO 4: return the mean over the images of ‖residual‖² / 2, sum(R .^ 2) / (2 * size(X, 2)).
    # Use broadcast operations only, as in the TODO steps. Flux differentiates this function, and Flux
    # cannot differentiate a write into an array, such as R[:, i] = ....

    throw(ErrorException("Oooops! The `dsm_loss(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
end

"""
    train_score_network!(model, X::Matrix{Float32}, σs::Vector{Float32}; steps::Int, batchsize::Int,
        η::Float64) -> Vector{Float32}

Train the score network by denoising score matching. Each step draws `batchsize` images, one noise
level from `σs` for each image, and standard Gaussian noise. Then the step takes one Adam step with
the learning rate `η` on `dsm_loss(...)`. The function updates `model` in place.

### Arguments
- `model`: the score network, built with `build_score_network(...)`.
- `X::Matrix{Float32}`: the training images, one column per image.
- `σs::Vector{Float32}`: the noise levels, from `noise_levels(...)`.
- `steps::Int`: the number of Adam steps.
- `batchsize::Int`: the number of images in each step.
- `η::Float64`: the learning rate of Adam.

### Returns
- `Vector{Float32}`: the loss at each step.
"""
function train_score_network!(model, X::Matrix{Float32}, σs::Vector{Float32}; steps::Int, batchsize::Int,
    η::Float64)::Vector{Float32}

    # initialize -
    d = size(X, 1); # the number of pixels
    n = size(X, 2); # the number of training images
    L = length(σs); # the number of noise levels
    opt_state = Flux.setup(Adam(η), model);
    loss_history = zeros(Float32, steps);

    for k ∈ 1:steps

        # a random batch of images, a random noise level for each image, and fresh noise -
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
- `X₀::Matrix{Float32}`: the starting images, one column per sample; `X₀` is not changed.
- `σs::Vector{Float32}`: the noise levels, largest first.
- `steps::Int`: the number of updates at each noise level.
- `ε::Float64`: the step size at the smallest noise level.

### Returns
- `Matrix{Float32}`: the samples, one column per sample.
"""
function annealed_langevin(model, X₀::Matrix{Float32}, σs::Vector{Float32}; steps::Int, ε::Float64)::Matrix{Float32}

    # TODO 1: copy the starting images, X = copy(X₀), so that X₀ does not change. Set the number of
    # pixels d = size(X, 1), the number of samples n = size(X, 2), and the smallest noise level
    # σ_L = σs[end].
    # TODO 2: for each noise level i in eachindex(σs), set the step size of the level,
    # α = Float32(ε * σs[i]^2 / σ_L^2), and the noise level of every sample, σ = fill(σs[i], n).
    # TODO 3: inside the loop of TODO 2, run `steps` updates. Each update draws the noise
    # Z = randn(Float32, d, n), and then sets X = X .+ (α / 2) .* score(model, X, σ) .+ sqrt(α) .* Z.
    # TODO 4: return X.

    throw(ErrorException("Oooops! The `annealed_langevin(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
end

"""
    nearest_memory_similarity(S::Matrix{Float32}, X::Matrix{Float32}) -> Vector{Float64}

Compute, for each column of `S`, the largest cosine similarity between the centered column and a
centered column of `X`. To center an image, the function subtracts its mean gray level from every
pixel. A centered column with norm zero, such as a constant image, has similarity `0`.

### Arguments
- `S::Matrix{Float32}`: the samples, one column per sample.
- `X::Matrix{Float32}`: the stored images, one column per image.

### Returns
- `Vector{Float64}`: the nearest-memory similarity of each sample, a number from `-1` to `1`.
"""
function nearest_memory_similarity(S::Matrix{Float32}, X::Matrix{Float32})::Vector{Float64}

    # TODO 1: make the matrix M = zeros(Float32, size(X)). For each column k of X, center the column,
    # centered = X[:, k] .- mean(X[:, k]). When norm(centered) > 0, store centered ./ norm(centered)
    # in column k of M; otherwise, leave column k of M at zero.
    # TODO 2: make the vector similarity = zeros(size(S, 2)).
    # TODO 3: for each column j of S, center the column, centered = S[:, j] .- mean(S[:, j]). When
    # norm(centered) > 0, compute the cosine similarity with every stored image,
    # cosines = transpose(M) * (centered ./ norm(centered)), and store Float64(maximum(cosines)) in
    # similarity[j]; otherwise, leave similarity[j] at 0.
    # TODO 4: return similarity.

    throw(ErrorException("Oooops! The `nearest_memory_similarity(...)` function is not implemented yet - " *
                         "we'd better fix that. Complete the TODO steps."))
end

end
