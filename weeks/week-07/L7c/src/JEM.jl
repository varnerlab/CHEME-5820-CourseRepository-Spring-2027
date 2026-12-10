# ------------------------------------------------------------------------------------------------ #
# JEM.jl
#
# The class energy of a softmax classifier, and a Langevin sampler that draws an input of one class
# from that energy (the L7c joint energy-based model example). The classifier is the softmax
# regression model of the course package, MySoftmaxRegressionClassificationModel.
#
# For an input x with d entries, the logit of class y is z_y(x) = W[y, 1:d]ᵀx + W[y, d + 1]. The
# class energy adds the term (λ/2)‖x‖², which grows for large inputs:
#
#   E(x, y) = -z_y(x) + (λ/2)‖x‖²
#
# Functions:
#   class_energy(x, y, model, λ)                     the energy E(x, y)
#   class_energy_gradient(x, y, model, λ)            the gradient of E(x, y) with respect to x
#   langevin_sample(y, model, λ, β, η, T, x₀)        T Langevin steps on E(x, y), starting from x₀
# ------------------------------------------------------------------------------------------------ #

"""
    class_energy(x::Vector{Float64}, y::Int, model::MySoftmaxRegressionClassificationModel,
        λ::Float64) -> Float64

Compute the energy of the input `x` for the class `y`, `E(x, y) = -z_y(x) + (λ/2)‖x‖²`, where
`z_y(x)` is entry `y` of the logits of `x`.

### Arguments
- `x::Vector{Float64}`: the input, one entry per pixel.
- `y::Int`: the class, from `1` to `K`.
- `model::MySoftmaxRegressionClassificationModel`: the trained classifier.
- `λ::Float64`: the weight of the term `(λ/2)‖x‖²`.

### Returns
- `Float64`: the energy `E(x, y)`.
"""
function class_energy(x::Vector{Float64}, y::Int, model::MySoftmaxRegressionClassificationModel,
    λ::Float64)::Float64

    # the logits of x, from the logits(...) function of the course package -
    z = logits(reshape(x, 1, length(x)), model); # a 1 × K matrix, one entry per class

    # minus the logit of class y, plus the term that grows for large inputs -
    return -z[1, y] + (λ / 2) * dot(x, x);
end

"""
    class_energy_gradient(x::Vector{Float64}, y::Int, model::MySoftmaxRegressionClassificationModel,
        λ::Float64) -> Vector{Float64}

Compute the gradient of the class energy `E(x, y)` with respect to the input `x`,
`∇E(x, y) = -W[y, 1:d] + λx`, where `W[y, 1:d]` holds the pixel weights of class `y`.

### Arguments
- `x::Vector{Float64}`: the input, one entry per pixel.
- `y::Int`: the class, from `1` to `K`.
- `model::MySoftmaxRegressionClassificationModel`: the trained classifier.
- `λ::Float64`: the weight of the term `(λ/2)‖x‖²`.

### Returns
- `Vector{Float64}`: the gradient, one entry per pixel.
"""
function class_energy_gradient(x::Vector{Float64}, y::Int, model::MySoftmaxRegressionClassificationModel,
    λ::Float64)::Vector{Float64}

    # the pixel weights of class y; the last column of W holds the biases -
    d = length(x);
    w = model.W[y, 1:d];

    # minus the pixel weights, plus the gradient of (λ/2)‖x‖² -
    return -w .+ λ .* x;
end

"""
    langevin_sample(y::Int, model::MySoftmaxRegressionClassificationModel, λ::Float64, β::Float64,
        η::Float64, T::Int, x₀::Vector{Float64}) -> Vector{Float64}

Run `T` steps of Langevin dynamics on the class energy `E(x, y)`, starting from the input `x₀`. Each
step moves `x` against the gradient, adds Gaussian noise, and clips each pixel to the interval
`[0, 1]`:

`x ← clamp.(x - η∇E(x, y) + √(2η/β) ξ, 0, 1)`, with `ξ` drawn from `randn`.

### Arguments
- `y::Int`: the class to sample, from `1` to `K`.
- `model::MySoftmaxRegressionClassificationModel`: the trained classifier.
- `λ::Float64`: the weight of the term `(λ/2)‖x‖²`.
- `β::Float64`: the inverse temperature, a positive number.
- `η::Float64`: the step size, zero or positive.
- `T::Int`: the number of steps.
- `x₀::Vector{Float64}`: the starting input, one entry per pixel.

### Returns
- `Vector{Float64}`: the input after `T` steps.

### Throws
- `ArgumentError`: when `β` is not positive, or when `η` is negative.
"""
function langevin_sample(y::Int, model::MySoftmaxRegressionClassificationModel, λ::Float64, β::Float64,
    η::Float64, T::Int, x₀::Vector{Float64})::Vector{Float64}

    # check the inverse temperature and the step size -
    if β <= 0.0
        throw(ArgumentError("the inverse temperature β must be positive; found $(β)"));
    end
    if η < 0.0
        throw(ArgumentError("the step size η must be zero or positive; found $(η)"));
    end

    # initialize -
    x = copy(x₀); # the current input; x₀ is not changed
    d = length(x); # the number of pixels

    # T Langevin steps on the class energy -
    for t ∈ 1:T
        g = class_energy_gradient(x, y, model, λ); # the gradient of the energy at x
        ξ = randn(d); # standard Gaussian noise, one draw per pixel
        x = x .- η .* g .+ sqrt(2 * η / β) .* ξ; # the Langevin step at the inverse temperature β
        x = clamp.(x, 0.0, 1.0); # keep each pixel in the interval [0, 1]
    end

    return x;
end
