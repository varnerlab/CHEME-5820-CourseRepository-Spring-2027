# ------------------------------------------------------------------------------------------------ #
# DiagonalStateSpace.jl: diagonal structured state space (S4) models (CHEME 5820 weeks 13 to 16)
#
# CHEME 5800 fixed the HiPPO-LegS matrices A and B and fit only the readout C. The models in this
# file learn A, B, C, and the step Δ. The state matrix is diagonal, with the eigenvalues of the
# normal part of the LegS matrix as the starting point, and each eigenvalue has the real part
# -exp(a), so every model is stable for every value of its parameters.
#
# A layer maps an input sequence to an output sequence as one causal convolution with the kernel
# K_j = Re(C Ā^(j-1) B̄). The functions that training differentiates use whole-array operations and
# no loops that write into arrays, because Zygote cannot differentiate code that writes into an
# array. The causal convolution has its own gradient rule, so Zygote never looks inside it.
#
# Arrays of sequences have the layout (channels, time, batch), the layout of Flux.
# ------------------------------------------------------------------------------------------------ #

"""
    legs_normal_modes(number_of_modes::Int) -> Tuple{Vector{ComplexF64}, Vector{ComplexF64}}

The starting eigenvalues and input weights of a diagonal state space model. The function builds
the LegS matrix `A` of size `N = 2 ⋅ number_of_modes`, adds `P Pᵀ` to get its normal part
`S = A + P Pᵀ`, and diagonalizes `S`. Every eigenvalue of `S` has real part `-1/2`, and they come
in complex conjugate pairs. The function keeps the one of each pair with a positive imaginary
part. Diagonalizing `S` is well conditioned, unlike diagonalizing `A` itself.

For `n, k = 0, …, N-1`, the LegS matrix has `A[n, k] = -sqrt((2n+1)(2k+1))` below the diagonal,
`-(n+1)` on the diagonal, and `0` above it, with `P[n] = sqrt(n + 1/2)` and the input vector
`b[n] = sqrt(2n + 1)`.

### Arguments
- `number_of_modes::Int`: the number of complex modes to return, at least `1`.

### Returns
The tuple `(Λ, b)`:
- `Λ::Vector{ComplexF64}`: the eigenvalues with a positive imaginary part, in the order that `eigen` returns them.
- `b::Vector{ComplexF64}`: the LegS input vector in the eigenvector basis, one weight per kept eigenvalue.

### Example
```julia
(Λ, b) = legs_normal_modes(8); # 8 modes; every real(Λ) is -0.5
```
"""
function legs_normal_modes(number_of_modes::Int)::Tuple{Vector{ComplexF64}, Vector{ComplexF64}}

    # check -
    if number_of_modes < 1 # at least one mode
        throw(ArgumentError("number_of_modes must be at least 1"));
    end

    # the LegS matrix A, the vector P, and the input vector b, with n, k = 0, …, N-1 -
    N = 2 * number_of_modes; # the size of the LegS matrix
    A = zeros(N, N); # filled below; zero above the diagonal
    P = zeros(N); # the low-rank correction
    b = zeros(N); # the input vector
    for n ∈ 0:(N - 1) # each row
        for k ∈ 0:(N - 1) # each column
            if n > k # below the diagonal
                A[n + 1, k + 1] = -sqrt((2n + 1) * (2k + 1));
            elseif n == k # on the diagonal
                A[n + 1, k + 1] = -(n + 1);
            end
        end
        P[n + 1] = sqrt(n + 0.5);
        b[n + 1] = sqrt(2n + 1);
    end

    # the normal part of A, and its eigenvalues and eigenvectors -
    S = A + P * P'; # the normal part: -1/2 times the identity plus a skew-symmetric matrix
    decomposition = eigen(S); # complex eigenvalues and eigenvectors
    b_modes = decomposition.vectors \ b; # the input vector in the eigenvector basis

    # keep the eigenvalue of each conjugate pair with a positive imaginary part -
    Λ = ComplexF64[];
    weights = ComplexF64[];
    for i ∈ 1:N # each eigenvalue
        if imag(decomposition.values[i]) > 0.0 # one of each pair
            push!(Λ, decomposition.values[i]);
            push!(weights, b_modes[i]);
        end
    end

    # return -
    return (Λ, weights);
end

"""
    discretize(layer::MyDiagonalStateSpaceLayer{T}) -> Tuple{Matrix{Complex{T}}, Matrix{Complex{T}}}

The zero-order hold of every mode of a diagonal state space layer, at the step of its channel:
`Ā = exp(Δ Λ)` and `B̄ = (Ā - 1) / Λ ⋅ (Br + im ⋅ Bi)`, entry by entry. Because the real part of
`Λ` is `-exp(a)`, every `|Ā|` is below `1`.

### Arguments
- `layer::MyDiagonalStateSpaceLayer{T}`: the layer, from the `build(...)` function.

### Returns
The tuple `(Ā, B̄)`, each of size `(modes, channels)`.

### Example
```julia
(Ā, B̄) = discretize(layer); # all(abs.(Ā) .< 1) is true
```
"""
function discretize(layer::MyDiagonalStateSpaceLayer{T})::Tuple{Matrix{Complex{T}}, Matrix{Complex{T}}} where {T<:AbstractFloat}

    # initialize -
    (modes, channels) = size(layer.a); # the number of modes and channels
    Ā = zeros(Complex{T}, modes, channels); # filled below
    B̄ = zeros(Complex{T}, modes, channels); # filled below

    # each mode of each channel -
    for c ∈ 1:channels # each channel
        Δ = exp(layer.logΔ[c]); # the step of channel c
        for n ∈ 1:modes # each mode
            Λ = -exp(layer.a[n, c]) + im * layer.ω[n, c]; # the eigenvalue
            Ā[n, c] = exp(Δ * Λ); # the zero-order hold of the state
            B̄[n, c] = (Ā[n, c] - 1) / Λ * (layer.Br[n, c] + im * layer.Bi[n, c]); # and of the input
        end
    end

    # return -
    return (Ā, B̄);
end

"""
    state_kernels(layer::MyDiagonalStateSpaceLayer{T}, L::Int) -> Tuple{Matrix{T}, Matrix{T}}

The response of every state of a layer to a unit input at the first step: the real and imaginary
parts of `B̄ Ā^(j-1)` for `j = 1, …, L`. The state of mode `n` of channel `c` at step `k` is the
causal convolution of these values with the input of channel `c`. The function works in real
arithmetic, with `Ā^(j-1) = exp(-(j-1) Δ exp(a)) (cos((j-1) Δ ω) + im sin((j-1) Δ ω))`, so that
Zygote can differentiate it quickly.

### Arguments
- `layer::MyDiagonalStateSpaceLayer{T}`: the layer.
- `L::Int`: the number of steps, at least `1`.

### Returns
The tuple `(real_part, imaginary_part)`. Each matrix has `L` rows and `modes ⋅ channels` columns,
and mode `n` of channel `c` is column `(c - 1) ⋅ modes + n`.

### Example
```julia
(Kre, Kim) = state_kernels(layer, 336);
```
"""
function state_kernels(layer::MyDiagonalStateSpaceLayer{T}, L::Int)::Tuple{Matrix{T}, Matrix{T}} where {T<:AbstractFloat}
    (real_part, imaginary_part) = state_kernel_arrays(layer, L); # each of size (L, modes, channels)
    (modes, channels) = size(layer.a);
    return (reshape(real_part, L, modes * channels), reshape(imaginary_part, L, modes * channels)); # mode n of channel c is column (c - 1) ⋅ modes + n
end

"""
    state_kernel_arrays(layer::MyDiagonalStateSpaceLayer{T}, L::Int) -> Tuple{Array{T,3}, Array{T,3}}

The values of the `state_kernels(...)` function as two arrays of size `(L, modes, channels)`.
Both `state_kernels(...)` and `convolution_kernel(...)` call this function.

### Arguments
- `layer::MyDiagonalStateSpaceLayer{T}`: the layer.
- `L::Int`: the number of steps, at least `1`.

### Returns
The tuple `(real_part, imaginary_part)` of `B̄ Ā^(j-1)`, each of size `(L, modes, channels)`.
"""
function state_kernel_arrays(layer::MyDiagonalStateSpaceLayer{T}, L::Int)::Tuple{Array{T,3}, Array{T,3}} where {T<:AbstractFloat}

    # check -
    if L < 1 # at least one step
        throw(ArgumentError("L must be at least 1"));
    end

    # the step of each channel, as a row, and the eigenvalue parts -
    (modes, channels) = size(layer.a);
    Δ = reshape(exp.(layer.logΔ), 1, channels); # the step of each channel (1 × channels)
    λr = -exp.(layer.a); # the real part of each eigenvalue (modes × channels)
    λi = layer.ω; # the imaginary part of each eigenvalue
    decay = Δ .* exp.(layer.a); # Δ times minus the real part: Ā = exp(-decay) (cos θ + im sin θ)
    θ = Δ .* layer.ω; # the angle that Ā turns in one step

    # B̄ = (Ā - 1) / Λ ⋅ B, written out in real and imaginary parts -
    Ār = exp.(-decay) .* cos.(θ); # real part of Ā
    Āi = exp.(-decay) .* sin.(θ); # imaginary part of Ā
    size_squared = λr .^ 2 .+ λi .^ 2; # |Λ|²
    Er = ((Ār .- 1) .* λr .+ Āi .* λi) ./ size_squared; # real part of (Ā - 1) / Λ
    Ei = (Āi .* λr .- (Ār .- 1) .* λi) ./ size_squared; # imaginary part of (Ā - 1) / Λ
    B̄r = Er .* layer.Br .- Ei .* layer.Bi; # real part of B̄
    B̄i = Er .* layer.Bi .+ Ei .* layer.Br; # imaginary part of B̄

    # the powers Ā^(j-1) for j = 1, …, L, laid out as (L, modes, channels) -
    steps = reshape(T.(0:(L - 1)), L, 1, 1); # j - 1
    magnitude = exp.(-steps .* reshape(decay, 1, modes, channels)); # |Ā|^(j-1)
    angle = steps .* reshape(θ, 1, modes, channels); # (j - 1) θ
    cosine = cos.(angle);
    sine = sin.(angle);

    # B̄ Ā^(j-1), real and imaginary parts -
    B̄r3 = reshape(B̄r, 1, modes, channels);
    B̄i3 = reshape(B̄i, 1, modes, channels);
    real_part = magnitude .* (cosine .* B̄r3 .- sine .* B̄i3);
    imaginary_part = magnitude .* (cosine .* B̄i3 .+ sine .* B̄r3);

    # return -
    return (real_part, imaginary_part);
end

"""
    convolution_kernel(layer::MyDiagonalStateSpaceLayer{T}, L::Int) -> Matrix{T}

The convolution kernel of each channel of a layer: `K[j, c] = Re(Σₙ C[n, c] B̄[n, c] Ā[n, c]^(j-1))`
for `j = 1, …, L`. The output of channel `c` at step `k` is `Σ_{j=1..k} K[k-j+1, c] u_j` plus the
skip term `D[c] u_k`.

### Arguments
- `layer::MyDiagonalStateSpaceLayer{T}`: the layer.
- `L::Int`: the number of steps, at least `1`.

### Returns
The kernel, of size `(L, channels)`.

### Example
```julia
K = convolution_kernel(layer, 336); # one column per channel
```
"""
function convolution_kernel(layer::MyDiagonalStateSpaceLayer{T}, L::Int)::Matrix{T} where {T<:AbstractFloat}

    # the response of every state, and the output weights laid out to match -
    (real_part, imaginary_part) = state_kernel_arrays(layer, L); # each (L, modes, channels)
    (modes, channels) = size(layer.a);
    Cr = reshape(layer.Cr, 1, modes, channels);
    Ci = reshape(layer.Ci, 1, modes, channels);

    # Re(C z) = Cr Re(z) - Ci Im(z), summed over the modes -
    K = sum(Cr .* real_part .- Ci .* imaginary_part; dims = 2); # (L, 1, channels)

    # return -
    return reshape(K, L, channels);
end

"""
    causal_convolution(K::AbstractMatrix{T}, U::AbstractArray{T,3}) -> Array{T,3}

The causal convolution of each channel of a batch of sequences with that channel's kernel:
`Y[c, k, b] = Σ_{j=1..k} K[k-j+1, c] U[c, j, b]`. The output at step `k` depends only on the
inputs up to step `k`. The function multiplies each channel by the lower-triangular Toeplitz
matrix of its kernel. A gradient rule gives Zygote both gradients directly.

### Arguments
- `K::AbstractMatrix{T}`: the kernels, size `(L, channels)`, one column per channel.
- `U::AbstractArray{T,3}`: the inputs, size `(channels, L, batch)`.

### Returns
The outputs, the same size as `U`.

### Errors
Throws a `DimensionMismatch` unless `size(K) == (size(U, 2), size(U, 1))`.

### Example
```julia
Y = causal_convolution(convolution_kernel(layer, size(U, 2)), U);
```
"""
function causal_convolution(K::AbstractMatrix{T}, U::AbstractArray{T,3})::Array{T,3} where {T<:AbstractFloat}

    # check -
    (channels, L, batch) = size(U);
    if size(K) != (L, channels) # one kernel column per channel, one row per step
        throw(DimensionMismatch("the kernel has size $(size(K)), but the inputs need ($(L), $(channels))"));
    end

    # one channel at a time: the Toeplitz matrix of its kernel times its sequences -
    inputs = permutedims(U, (2, 3, 1)); # (L, batch, channels): each channel is one contiguous block
    outputs = zeros(T, L, batch, channels); # filled below
    toeplitz = zeros(T, L, L); # reused for each channel
    for c ∈ 1:channels # each channel
        fill_toeplitz!(toeplitz, K, c); # the lower-triangular Toeplitz matrix of K[:, c]
        mul!(view(outputs, :, :, c), toeplitz, view(inputs, :, :, c)); # (L × L) times (L × batch)
    end

    # return, in the (channels, L, batch) layout -
    return permutedims(outputs, (3, 1, 2));
end

"""
    fill_toeplitz!(toeplitz::Matrix{T}, K::AbstractMatrix{T}, c::Int) -> Nothing

Fill `toeplitz` with the lower-triangular Toeplitz matrix of the kernel `K[:, c]`: entry `(k, j)`
is `K[k-j+1, c]` when `k ≥ j` and `0` otherwise.

### Arguments
- `toeplitz::Matrix{T}`: the matrix to fill, size `(L, L)`.
- `K::AbstractMatrix{T}`: the kernels, size `(L, channels)`.
- `c::Int`: the channel.

### Returns
`nothing`; the function writes into `toeplitz`.
"""
function fill_toeplitz!(toeplitz::Matrix{T}, K::AbstractMatrix{T}, c::Int)::Nothing where {T<:AbstractFloat}
    L = size(toeplitz, 1);
    for j ∈ 1:L # each column
        for k ∈ 1:(j - 1) # above the diagonal
            toeplitz[k, j] = zero(T);
        end
        for k ∈ j:L # on and below the diagonal
            toeplitz[k, j] = K[k - j + 1, c];
        end
    end
    return nothing;
end

# The gradient rule of the causal_convolution(...) function. For the outputs Y = causal_convolution(K, U)
# and the gradient dY of a loss with respect to Y, the rule returns
#   dU[c, j, b] = Σ_{k≥j} K[k-j+1, c] dY[c, k, b], the transpose of each Toeplitz matrix times dY, and
#   dK[m, c] = Σ_b Σ_k dY[c, k, b] U[c, k-m+1, b], the sum of the m-th diagonal of dY_c U_cᵀ.
function ChainRulesCore.rrule(::typeof(causal_convolution), K::AbstractMatrix{T}, U::AbstractArray{T,3}) where {T<:AbstractFloat}

    # the forward pass -
    Y = causal_convolution(K, U);

    # the backward pass: a named function that Zygote calls with dY -
    pullback = CausalConvolutionPullback(K, U);
    return (Y, pullback);
end

"""
    CausalConvolutionPullback{T}

The backward pass of `causal_convolution(...)`. It stores the kernels `K` and the inputs `U` of
the forward pass, and Zygote calls it with the gradient of the loss with respect to the outputs.
"""
struct CausalConvolutionPullback{T<:AbstractFloat, MK<:AbstractMatrix{T}, AU<:AbstractArray{T,3}}
    K::MK # the kernels of the forward pass, size (L, channels)
    U::AU # the inputs of the forward pass, size (channels, L, batch)
end

function (pullback::CausalConvolutionPullback{T})(dY_raw) where {T<:AbstractFloat}

    # a loss that does not use the outputs gives no gradient -
    K = pullback.K;
    U = pullback.U;
    gradient_of_outputs = ChainRulesCore.unthunk(dY_raw);
    if gradient_of_outputs isa ChainRulesCore.AbstractZero # nothing flows back
        return (ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent(), ChainRulesCore.ZeroTangent());
    end

    # the gradient with respect to the outputs, as a plain array of the precision of the inputs -
    dY = Array{T}(gradient_of_outputs); # (channels, L, batch)
    (channels, L, batch) = size(U);

    # one channel at a time -
    inputs = permutedims(U, (2, 3, 1)); # (L, batch, channels)
    gradients = permutedims(dY, (2, 3, 1)); # (L, batch, channels)
    dU = zeros(T, L, batch, channels); # filled below
    dK = zeros(T, L, channels); # filled below
    toeplitz = zeros(T, L, L); # reused for each channel
    products = zeros(T, L, L); # dY_c U_cᵀ, reused for each channel
    for c ∈ 1:channels # each channel
        fill_toeplitz!(toeplitz, K, c);
        mul!(view(dU, :, :, c), transpose(toeplitz), view(gradients, :, :, c)); # the transpose times dY
        mul!(products, view(gradients, :, :, c), transpose(view(inputs, :, :, c))); # entry (k, j): Σ_b dY[k, b] U[j, b]
        for j ∈ 1:L # sum each diagonal: entry (k, j) belongs to K[k-j+1]
            for k ∈ j:L
                dK[k - j + 1, c] += products[k, j];
            end
        end
    end

    # return the gradients of the function, K, and U -
    return (ChainRulesCore.NoTangent(), dK, permutedims(dU, (3, 1, 2)));
end

"""
    (layer::MyDiagonalStateSpaceLayer{T})(U::AbstractArray{T,3}) -> Array{T,3}

Apply a diagonal state space layer to a batch of sequences: the causal convolution of each channel
with its kernel, plus the skip term `D ⋅ u`.

### Arguments
- `U::AbstractArray{T,3}`: the inputs, size `(channels, L, batch)`.

### Returns
The outputs, the same size as `U`.

### Example
```julia
Y = layer(U); # U is (channels, L, batch)
```
"""
function (layer::MyDiagonalStateSpaceLayer{T})(U::AbstractArray{T,3})::Array{T,3} where {T<:AbstractFloat}
    K = convolution_kernel(layer, size(U, 2)); # one kernel column per channel
    return causal_convolution(K, U) .+ layer.D .* U; # the convolution plus the skip term
end

"""
    run_recurrence(layer::MyDiagonalStateSpaceLayer{T}, U::AbstractMatrix{<:Real}) -> Matrix{T}

Apply a layer to one input sequence one step at a time, with no convolution:
`x₀ = 0`, `x_k = Ā x_{k-1} + B̄ u_k`, and `y_k = Re(Σₙ C x_k) + D u_k` for each channel. The
result equals the layer's convolution, up to round-off.

### Arguments
- `layer::MyDiagonalStateSpaceLayer{T}`: the layer.
- `U::AbstractMatrix{<:Real}`: one input sequence, size `(channels, L)`.

### Returns
The outputs, size `(channels, L)`.

### Example
```julia
Y = run_recurrence(layer, U[:, :, 1]); # equals layer(U)[:, :, 1]
```
"""
function run_recurrence(layer::MyDiagonalStateSpaceLayer{T}, U::AbstractMatrix{<:Real})::Matrix{T} where {T<:AbstractFloat}

    # initialize -
    (Ā, B̄) = discretize(layer); # each (modes, channels)
    (modes, channels) = size(layer.a);
    L = size(U, 2); # the number of steps
    x = zeros(Complex{T}, modes, channels); # the state before the first step
    Y = zeros(T, channels, L); # the outputs, filled below

    # each step: update every state, then read every channel -
    for k ∈ 1:L # each step
        for c ∈ 1:channels # each channel
            output = zero(T); # Re(Σₙ C x_k)
            for n ∈ 1:modes # each mode
                x[n, c] = Ā[n, c] * x[n, c] + B̄[n, c] * U[c, k];
                output = output + real((layer.Cr[n, c] + im * layer.Ci[n, c]) * x[n, c]);
            end
            Y[c, k] = output + layer.D[c] * U[c, k]; # plus the skip term
        end
    end

    # return -
    return Y;
end

"""
    (model::MyDeepStateSpaceModel{T})(U::AbstractArray{T,3}) -> Array{T,3}

Apply a deep S4 model to a batch of sequences. At every step, the input map lifts the input to
`width` channels. Each layer then adds `Wmix gelu(layer(z)) + bmix` to the running signal `z`,
and the output map reads the final `z`.

### Arguments
- `U::AbstractArray{T,3}`: the inputs, size `(inputs, L, batch)`.

### Returns
The outputs, size `(outputs, L, batch)`.

### Example
```julia
Ŷ = model(U); # U is (inputs, L, batch)
```
"""
function (model::MyDeepStateSpaceModel{T})(U::AbstractArray{T,3})::Array{T,3} where {T<:AbstractFloat}

    # the input map, at every step of every sequence -
    (inputs, L, batch) = size(U);
    width = size(model.Win, 1);
    Z = reshape(model.Win * reshape(U, inputs, L * batch) .+ model.bin, width, L, batch);

    # each layer adds a mixed, nonlinear copy of its output -
    for ℓ ∈ 1:length(model.layers) # each layer
        Y = model.layers[ℓ](Z); # the causal convolution of each channel, plus the skip term
        mixed = model.Wmix[ℓ] * reshape(gelu.(Y), width, L * batch) .+ model.bmix[ℓ]; # mix the channels
        Z = Z .+ reshape(mixed, width, L, batch); # the running signal
    end

    # the output map -
    outputs = model.Wout * reshape(Z, width, L * batch) .+ model.bout;
    return reshape(outputs, size(model.Wout, 1), L, batch);
end

"""
    run_recurrence(model::MyDeepStateSpaceModel{T}, U::AbstractMatrix{<:Real}) -> Matrix{T}

Apply a deep S4 model to one input sequence one step at a time, with no convolution. At each step,
every layer updates its complex states from the running signal, and the next layer reads the
result. This is the model written as a recurrent network. The result equals the model's
convolution, up to round-off.

### Arguments
- `model::MyDeepStateSpaceModel{T}`: the model.
- `U::AbstractMatrix{<:Real}`: one input sequence, size `(inputs, L)`.

### Returns
The outputs, size `(outputs, L)`.

### Example
```julia
Ŷ = run_recurrence(model, U[:, :, 1]); # equals model(U)[:, :, 1]
```
"""
function run_recurrence(model::MyDeepStateSpaceModel{T}, U::AbstractMatrix{<:Real})::Matrix{T} where {T<:AbstractFloat}

    # initialize: the discrete matrices and the complex states of each layer -
    number_of_layers = length(model.layers);
    L = size(U, 2); # the number of steps
    discrete = Tuple{Matrix{Complex{T}}, Matrix{Complex{T}}}[]; # (Ā, B̄) of each layer
    states = Matrix{Complex{T}}[]; # the states of each layer, (modes, width)
    for ℓ ∈ 1:number_of_layers # each layer
        push!(discrete, discretize(model.layers[ℓ]));
        push!(states, zeros(Complex{T}, size(model.layers[ℓ].a)));
    end
    Ŷ = zeros(T, size(model.Wout, 1), L); # the outputs, filled below

    # each step -
    for k ∈ 1:L # each step
        z = model.Win * U[:, k] .+ model.bin; # the input map
        for ℓ ∈ 1:number_of_layers # each layer
            layer = model.layers[ℓ];
            (Ā, B̄) = discrete[ℓ];
            x = states[ℓ];
            (modes, width) = size(x);
            y = zeros(T, width); # the output of this layer at step k
            for c ∈ 1:width # each channel
                for n ∈ 1:modes # each mode
                    x[n, c] = Ā[n, c] * x[n, c] + B̄[n, c] * z[c];
                    y[c] = y[c] + real((layer.Cr[n, c] + im * layer.Ci[n, c]) * x[n, c]);
                end
                y[c] = y[c] + layer.D[c] * z[c]; # the skip term
            end
            z = z .+ model.Wmix[ℓ] * gelu.(y) .+ model.bmix[ℓ]; # the running signal
        end
        Ŷ[:, k] = model.Wout * z .+ model.bout; # the output map
    end

    # return -
    return Ŷ;
end
