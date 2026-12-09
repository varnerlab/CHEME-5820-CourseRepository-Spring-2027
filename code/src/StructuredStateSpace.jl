# ================================================================================================ #
# StructuredStateSpace.jl
#
# Structured state space models with HiPPO-LegS state and input matrices (week 15, L15c). Each
# input channel j drives its own LegS filter of order h, the continuous model
#
#   dx/dt = A x + B u,    A = blockdiag(A_LegS, …, A_LegS),    B = blockdiag(b_LegS, …, b_LegS)
#
# with the LegS entries, for i, k = 1, …, h,
#
#   a_ik = −sqrt((2i − 1)(2k − 1)) if i > k,   a_ii = −i,   a_ik = 0 if i < k,   b_i = sqrt(2i − 1)
#
# build(...) in Factory.jl discretizes the model with the bilinear discretization (the default, as
# in S4) or the zero-order hold (discretize in GeneNetworks.jl). The discrete model steps
# x_k = Ā x_{k-1} + B̄ u_k, and the readout C maps the hidden state to the output, ŷ_k = C x_k.
# Only C is fit to data.
#
# Functions in this file:
#   legs(...)          the continuous LegS state and input matrices, one block per input channel
#   rollout(...)       the hidden states of a model for an input sequence, one row per step
#   fit_readout!(...)  fit the readout C by ridge regression on the hidden states
# ================================================================================================ #

"""
    legs(h::Int64, d_in::Int64 = 1) -> Tuple{Matrix{Float64}, Matrix{Float64}}

Build the continuous HiPPO-LegS state matrix `A` and input matrix `B` of order `h` for `d_in`
input channels. Each channel gets its own `h × h` LegS block on the diagonal of `A`, and column
`j` of `B` holds the LegS input vector in the rows of block `j`. For `i, k = 1, …, h`, the
entries of one block are

    a_ik = −sqrt((2i − 1)(2k − 1)) if i > k,   a_ii = −i,   a_ik = 0 if i < k,   b_i = sqrt(2i − 1)

Each block is lower triangular, so its eigenvalues are its diagonal entries `−1, −2, …, −h`.

### Arguments
- `h::Int64`: the LegS order of each channel (at least one).
- `d_in::Int64`: the number of input channels (default `1`).

### Returns
A tuple `(A, B)`: `A` has size `(h ⋅ d_in, h ⋅ d_in)`, and `B` has size `(h ⋅ d_in, d_in)`.

### Example
```julia
(A, B) = legs(4, 2); # two channels, four hidden states each
```
"""
function legs(h::Int64, d_in::Int64 = 1)::Tuple{Matrix{Float64}, Matrix{Float64}}

    # check the sizes -
    if (h < 1) || (d_in < 1) # both sizes must be at least one
        throw(ArgumentError("h and d_in must each be at least 1"));
    end

    # the LegS block of one channel: lower triangular, with -i on the diagonal -
    A_block = zeros(h, h); # the h × h LegS state matrix
    b_block = zeros(h); # the LegS input vector
    for i ∈ 1:h # each row
        b_block[i] = sqrt(2 * i - 1); # the input weight of hidden state i
        for k ∈ 1:h # each column
            if i > k # below the diagonal
                A_block[i, k] = -sqrt((2 * i - 1) * (2 * k - 1));
            elseif i == k # on the diagonal
                A_block[i, k] = -i;
            end # above the diagonal stays zero
        end
    end

    # place one copy of the block per input channel -
    H = h * d_in; # number of entries of the hidden state
    A = zeros(H, H); # the block-diagonal state matrix
    B = zeros(H, d_in); # the input matrix: channel j feeds only block j
    for j ∈ 1:d_in # each input channel
        rows = ((j - 1) * h + 1):(j * h); # the rows of block j
        A[rows, rows] = A_block; # the LegS block of channel j
        B[rows, j] = b_block; # channel j drives only its own block
    end

    # return -
    return (A, B);
end

"""
    rollout(model::MyMimoLegSHippoModel, U::AbstractMatrix{<:Real}) -> Matrix{Float64}

Step the hidden state of `model` through the input sequence `U`, starting from `model.x₀`, with
the recursion `x_k = Ā x_{k-1} + B̄ u_k`. Row `k` of `U` is the input `u_k`.

### Arguments
- `model::MyMimoLegSHippoModel`: a model from `build(MyMimoLegSHippoModel, (...))`.
- `U::AbstractMatrix{<:Real}`: the input sequence, size `(T, d_in)`, one row per time step.

### Returns
The hidden states `X`, size `(T, H)`: row `k` holds `x_k`, the state after input `u_k`.
The readout gives the outputs as `X * model.C'`, one row per time step.

### Example
```julia
X = rollout(model, U); # one row of hidden states per row of U
```
"""
function rollout(model::MyMimoLegSHippoModel, U::AbstractMatrix{<:Real})::Matrix{Float64}

    # check the input width -
    if size(U, 2) != model.d_in # one column per input channel
        throw(DimensionMismatch("U has $(size(U, 2)) columns; the model has d_in = $(model.d_in) input channels"));
    end

    # initialize -
    T = size(U, 1); # number of time steps
    H = size(model.Ā, 1); # number of entries of the hidden state
    X = zeros(T, H); # the hidden states, one row per step
    x = copy(model.x₀); # the hidden state before the first step

    # step the recursion x_k = Ā x_{k-1} + B̄ u_k -
    for k ∈ 1:T # each time step
        x = model.Ā * x + model.B̄ * U[k, :]; # the new hidden state
        X[k, :] = x; # store it in row k
    end

    # return -
    return X;
end

"""
    fit_readout!(model::MyMimoLegSHippoModel, X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real};
        δ::Float64 = 1.0) -> Matrix{Float64}

Fit the readout of `model` by ridge regression, and store it in `model.C`. The fit minimizes
`Σ_k ‖y_k − C x_k‖² + δ ‖C‖²`, whose solution is `Cᵀ = (XᵀX + δI)⁻¹ XᵀY`. The function solves
that linear system; it does not form the inverse.

### Arguments
- `model::MyMimoLegSHippoModel`: the model whose readout is fit; `model.C` is replaced.
- `X::AbstractMatrix{<:Real}`: the hidden states, size `(T, H)`, from [`rollout`](@ref).
- `Y::AbstractMatrix{<:Real}`: the targets, size `(T, d_out)`; row `k` is the output wanted from `x_k`.
- `δ::Float64`: the regularization parameter, at least zero (default `1.0`).

### Returns
The readout `C`, size `(d_out, H)`, the same matrix now stored in `model.C`.

### Example
```julia
C = fit_readout!(model, X, Y; δ = 1.0);
Ŷ = X * model.C'; # the fitted outputs, one row per time step
```
"""
function fit_readout!(model::MyMimoLegSHippoModel, X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real};
    δ::Float64 = 1.0)::Matrix{Float64}

    # check the inputs -
    if size(X, 1) != size(Y, 1) # one target row per hidden-state row
        throw(DimensionMismatch("X has $(size(X, 1)) rows and Y has $(size(Y, 1)); they must match"));
    end
    if size(X, 2) != size(model.Ā, 1) # one column per hidden state
        throw(DimensionMismatch("X has $(size(X, 2)) columns; the model has $(size(model.Ā, 1)) hidden states"));
    end
    if size(Y, 2) != model.d_out # one column per output channel
        throw(DimensionMismatch("Y has $(size(Y, 2)) columns; the model has d_out = $(model.d_out) output channels"));
    end
    if δ < 0.0 # the regularization parameter cannot be negative
        throw(ArgumentError("δ must be at least zero"));
    end

    # the ridge normal equations (XᵀX + δI) Cᵀ = XᵀY -
    H = size(X, 2); # number of hidden states
    G = X' * X + δ * Matrix{Float64}(I, H, H); # the regularized Gram matrix (H × H)
    Cᵀ = G \ (X' * Y); # solve for the transposed readout (H × d_out)

    # store and return the readout -
    model.C = Matrix{Float64}(Cᵀ'); # the readout, d_out × H
    return model.C;
end
