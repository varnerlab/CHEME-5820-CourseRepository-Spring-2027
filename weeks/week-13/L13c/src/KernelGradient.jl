# L13c: the convolution kernel of one mode and its gradient, for the advanced notebook.
#
# This file is supplied: you do not change it. One mode has the eigenvalue λ = -exp(α) + im ⋅ ω, the
# step Δ = exp(s), and the complex weight g = c ⋅ b, the product of its output and input weights.
# The advanced notebook derives every formula in this file.

"""
    mode_response(λ::ComplexF64, Δ::Float64, L::Int) -> Vector{ComplexF64}

The response of one mode to a unit input, `φ_ℓ = (exp(λ(ℓ+1)Δ) - exp(λℓΔ)) / λ`, at the lags
`ℓ = 0, …, L-1`.

### Arguments
- `λ::ComplexF64`: the eigenvalue of the mode, not zero.
- `Δ::Float64`: the step, above zero.
- `L::Int`: the number of lags.

### Returns
The `L` values of the response, with lag `ℓ` in entry `ℓ + 1`.
"""
function mode_response(λ::ComplexF64, Δ::Float64, L::Int)::Vector{ComplexF64}
    φ = zeros(ComplexF64, L); # filled below
    for ℓ ∈ 0:(L - 1) # each lag
        φ[ℓ + 1] = (exp(λ * (ℓ + 1) * Δ) - exp(λ * ℓ * Δ)) / λ;
    end
    return φ;
end

"""
    mode_kernel(θ::Vector{Float64}, L::Int) -> Vector{Float64}

The convolution kernel of one mode, `κ_ℓ = Re(g φ_ℓ)`, at the lags `ℓ = 0, …, L-1`.

### Arguments
- `θ::Vector{Float64}`: the five parameters `[α, ω, s, Re(g), Im(g)]`.
- `L::Int`: the number of lags.

### Returns
The `L` values of the kernel, with lag `ℓ` in entry `ℓ + 1`.
"""
function mode_kernel(θ::Vector{Float64}, L::Int)::Vector{Float64}
    (α, ω, s, g_real, g_imag) = θ; # unpack the parameters
    λ = -exp(α) + im * ω; # the eigenvalue
    φ = mode_response(λ, exp(s), L); # the response at every lag
    return real.((g_real + im * g_imag) .* φ);
end

"""
    mode_kernel_gradient(θ::Vector{Float64}, L::Int) -> Matrix{Float64}

The derivatives of the convolution kernel of one mode with respect to its five parameters.

### Arguments
- `θ::Vector{Float64}`: the five parameters `[α, ω, s, Re(g), Im(g)]`.
- `L::Int`: the number of lags.

### Returns
The derivatives, size `(L, 5)`. Entry `(ℓ + 1, i)` is the derivative of `κ_ℓ` with respect to
parameter `i`.
"""
function mode_kernel_gradient(θ::Vector{Float64}, L::Int)::Matrix{Float64}

    # initialize -
    (α, ω, s, g_real, g_imag) = θ; # unpack the parameters
    λ = -exp(α) + im * ω; # the eigenvalue
    Δ = exp(s); # the step
    g = g_real + im * g_imag; # the weight
    φ = mode_response(λ, Δ, L); # the response at every lag
    J = zeros(L, 5); # filled below, one column per parameter

    # each lag -
    for ℓ ∈ 0:(L - 1)
        now = exp(λ * ℓ * Δ); # the mode at the start of the step
        next = exp(λ * (ℓ + 1) * Δ); # the mode at the end of the step
        dφ_dλ = ((ℓ + 1) * Δ * next - ℓ * Δ * now) / λ - φ[ℓ + 1] / λ; # the derivative with respect to λ
        dφ_dΔ = (ℓ + 1) * next - ℓ * now; # the derivative with respect to Δ
        J[ℓ + 1, 1] = real(g * dφ_dλ * (-exp(α))); # α, because dλ/dα = -exp(α)
        J[ℓ + 1, 2] = real(g * dφ_dλ * im); # ω, because dλ/dω = im
        J[ℓ + 1, 3] = Δ * real(g * dφ_dΔ); # s, because dΔ/ds = Δ
        J[ℓ + 1, 4] = real(φ[ℓ + 1]); # the real part of g
        J[ℓ + 1, 5] = -imag(φ[ℓ + 1]); # the imaginary part of g
    end

    # return -
    return J;
end
