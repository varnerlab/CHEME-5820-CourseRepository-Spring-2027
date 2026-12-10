# ------------------------------------------------------------------------------------------------ #
# Boltzmann.jl
#
# Boltzmann machines (CHEME 5820 weeks 6 and 7): networks of spins, each -1 or +1, that visit their
# states with the Boltzmann probability P(s) = exp(−β⋅E(s))/Z. A simple Boltzmann machine connects
# every pair of units; a restricted Boltzmann machine (RBM) connects each visible unit to each
# hidden unit and no two units of the same layer.
#
# Public functions:
#   sample(model::MySimpleBoltzmannMachineModel, sₒ; T, β)
#                                  draws T states of a Boltzmann machine, starting from sₒ
#   sample(model::MyRestrictedBoltzmannMachineModel, vₒ; T, β)
#                                  alternates h given v and v given h, starting from the visible state vₒ
#   learn(model::MyRestrictedBoltzmannMachineModel, data, p; ...)
#                                  fits an RBM to the columns of data by contrastive divergence
#   learn(model::MySimpleBoltzmannMachineModel, X; ...)
#                                  fits a Boltzmann machine to the columns of X by gradient ascent
#
# sample(...) adds methods to the sample function of the Distributions and StatsBase packages, so
# that a notebook that loads StatsBase and the course package can call sample(1:3, 2) and
# sample(model, sₒ) by the same name.
#
# Random numbers: every function draws from Julia's default random number generator, so
# Random.seed!(...) before a call makes the result the same on every run.
# ------------------------------------------------------------------------------------------------ #

# -- PRIVATE METHODS BELOW HERE ------------------------------------------------------------------- #
"""
    _sample(model::MyRestrictedBoltzmannMachineModel, pass::MyRBMFeedForwardPassModel, sₒ::Vector{Int};
        T::Int = 100, β::Float64 = 1.0) -> Array{Int,2}

Hold the visible state `sₒ` fixed, and draw the hidden state `T` times.

### Returns
- `Array{Int,2}`: the hidden states, `m × T`: one draw per column.
"""
function _sample(model::MyRestrictedBoltzmannMachineModel, pass::MyRBMFeedForwardPassModel, sₒ::Vector{Int};
    T::Int = 100, β::Float64 = 1.0)

    # initialize -
    W = model.W; # weight matrix, visible × hidden
    b = model.b; # hidden bias vector

    number_of_hidden_neurons = length(b); # the number of hidden units, m
    S = zeros(Int, number_of_hidden_neurons, T); # one hidden state per column
    h = zeros(Float64, number_of_hidden_neurons); # the hidden state
    IN = zeros(Float64, number_of_hidden_neurons); # the input to each hidden unit

    # the visible state stays fixed; we draw the hidden state -
    v = copy(sₒ);
    for t ∈ 1:T

        # compute the input to each hidden unit -
        for i ∈ 1:number_of_hidden_neurons
            IN[i] = dot(W[:, i], v) + b[i];
        end

        # draw each hidden unit: +1 with probability 1/(1 + exp(−2βIN[i])), otherwise -1 -
        for i ∈ 1:number_of_hidden_neurons
            pᵢ = (1 / (1 + exp(-2 * β * IN[i])));
            flag = rand(Bernoulli(pᵢ)); # 1 with probability pᵢ, otherwise 0
            if (flag == 1)
                h[i] = 1;
            else
                h[i] = -1;
            end
        end

        S[:, t] .= h; # store this draw
    end

    # return the draws -
    return S;
end

"""
    _sample(model::MyRestrictedBoltzmannMachineModel, pass::MyRBMFeedbackPassModel, sₒ::Vector{Int};
        T::Int = 100, β::Float64 = 1.0) -> Array{Int,2}

Hold the hidden state `sₒ` fixed, and draw the visible state `T` times.

### Returns
- `Array{Int,2}`: the visible states, `n × T`: one draw per column.
"""
function _sample(model::MyRestrictedBoltzmannMachineModel, pass::MyRBMFeedbackPassModel, sₒ::Vector{Int};
    T::Int = 100, β::Float64 = 1.0)

    # initialize -
    W = model.W; # weight matrix, visible × hidden
    a = model.a; # visible bias vector

    number_of_visible_neurons = length(a); # the number of visible units, n
    v = zeros(Float64, number_of_visible_neurons); # the visible state
    S = zeros(Int, number_of_visible_neurons, T); # one visible state per column
    IN = zeros(Float64, number_of_visible_neurons); # the input to each visible unit

    # the hidden state stays fixed; we draw the visible state -
    h = copy(sₒ);
    for t ∈ 1:T

        # compute the input to each visible unit -
        for i ∈ 1:number_of_visible_neurons
            IN[i] = dot(W[i, :], h) + a[i];
        end

        # draw each visible unit: +1 with probability 1/(1 + exp(−2βIN[i])), otherwise -1 -
        for i ∈ 1:number_of_visible_neurons
            pᵢ = (1 / (1 + exp(-2 * β * IN[i])));
            flag = rand(Bernoulli(pᵢ)); # 1 with probability pᵢ, otherwise 0
            if (flag == 1)
                v[i] = 1;
            else
                v[i] = -1;
            end
        end

        S[:, t] .= v; # store this draw
    end

    # return the draws -
    return S;
end
# -- PRIVATE METHODS ABOVE HERE ------------------------------------------------------------------- #

# -- PUBLIC METHODS BELOW HERE -------------------------------------------------------------------- #
"""
    sample(model::MySimpleBoltzmannMachineModel, sₒ::Vector{Int64};
        T::Int64 = 100, β::Float64 = 1.0) -> Array{Int64,2}

Draw a sequence of `T` states of a Boltzmann machine, starting from the state `sₒ`. Each step
updates the units one at a time, in order (Gibbs sampling): unit `i` becomes `+1` with probability
`1/(1 + exp(−2β⋅hᵢ))`, where `hᵢ = Σⱼ Wᵢⱼ⋅sⱼ + bᵢ` is its input from the current state, and `-1`
otherwise. Over many steps, the fraction of steps spent in each state approaches its Boltzmann
probability `exp(−β⋅E(s))/Z`.

### Arguments
- `model::MySimpleBoltzmannMachineModel`: the machine, with the weights `W` and the biases `b`.
- `sₒ::Vector{Int64}`: the starting state, one spin (`-1` or `+1`) per unit.
- `T::Int64 = 100`: the number of states to return, the starting state included.
- `β::Float64 = 1.0`: the inverse temperature. A larger `β` makes low-energy states more likely.

### Returns
- `Array{Int64,2}`: the states, `N × T`: column `t` is the state after step `t − 1`, and column 1
  is `sₒ`.
"""
function sample(model::MySimpleBoltzmannMachineModel, sₒ::Vector{Int64};
    T::Int64 = 100, β::Float64 = 1.0)::Array{Int64,2}

    # initialize -
    W = model.W; # weight matrix
    b = model.b; # bias vector

    number_of_neurons = length(sₒ); # the number of units, N
    S = zeros(Int64, number_of_neurons, T); # one state per column
    h = zeros(Float64, number_of_neurons); # the input to each unit

    # store the starting state -
    s = copy(sₒ);
    S[:, 1] .= s;

    # main loop: one step per column. A step updates the units one at a time, and each unit's input
    # uses the units already updated in this step, so that the states follow the Boltzmann
    # probabilities. (Updating every unit at once from the old state does not.) -
    for t ∈ 2:T

        # draw each unit in turn: +1 with probability 1/(1 + exp(−2βhᵢ)), otherwise -1 -
        for i ∈ 1:number_of_neurons
            h[i] = dot(W[i, :], s) + b[i]; # the input to unit i, from the current state
            pᵢ = (1 / (1 + exp(-2 * β * h[i])));
            flag = rand(Bernoulli(pᵢ)); # 1 with probability pᵢ, otherwise 0
            if (flag == 1)
                s[i] = 1;
            else
                s[i] = -1;
            end
        end

        S[:, t] .= s; # store the new state
    end

    # return the states -
    return S;
end

"""
    sample(model::MyRestrictedBoltzmannMachineModel, vₒ::Vector{Int};
        T::Int = 100, β::Float64 = 1.0) -> Tuple{Array{Int,2}, Array{Int,2}}

Draw a sequence of `T` states of a restricted Boltzmann machine, starting from the visible state
`vₒ`. The first step draws the hidden state `h` given `vₒ`. Each later step draws `v` given `h`
and then `h` given the new `v`.

### Arguments
- `model::MyRestrictedBoltzmannMachineModel`: the machine, with the fields `W`, `b`, and `a`.
- `vₒ::Vector{Int}`: the starting visible state, one spin (`-1` or `+1`) per visible unit.
- `T::Int = 100`: the number of states to return.
- `β::Float64 = 1.0`: the inverse temperature.

### Returns
- `(V, H)`: the visible states `V` (`n × T`) and the hidden states `H` (`m × T`). Column 1 of `V`
  is `vₒ`, and column 1 of `H` is the hidden state drawn from `vₒ`.
"""
function sample(model::MyRestrictedBoltzmannMachineModel, vₒ::Vector{Int};
    T::Int = 100, β::Float64 = 1.0)

    # initialize -
    W = model.W; # weight matrix, visible × hidden
    b = model.b; # hidden bias vector
    a = model.a; # visible bias vector

    number_of_visible_neurons = length(a); # the number of visible units, n
    number_of_hidden_neurons = length(b); # the number of hidden units, m

    V = zeros(Int, number_of_visible_neurons, T); # the visible states, one per column
    H = zeros(Int, number_of_hidden_neurons, T); # the hidden states, one per column
    v = copy(vₒ); # the visible state
    h = zeros(Int, number_of_hidden_neurons); # the hidden state
    IN_h = zeros(Float64, number_of_hidden_neurons); # the input to each hidden unit
    IN_v = zeros(Float64, number_of_visible_neurons); # the input to each visible unit

    # store the starting visible state, and draw the first hidden state from it -
    V[:, 1] .= v;
    for k ∈ 1:number_of_hidden_neurons
        IN_h[k] = dot(W[:, k], v) + b[k];
    end
    for k ∈ 1:number_of_hidden_neurons
        pᵢ = (1 / (1 + exp(-2 * β * IN_h[k])));
        flag = rand(Bernoulli(pᵢ)); # 1 with probability pᵢ, otherwise 0
        if (flag == 1)
            h[k] = 1;
        else
            h[k] = -1;
        end
    end
    H[:, 1] .= h;

    # main loop: draw v given h, then h given v -
    for t ∈ 2:T

        # draw the visible state given the hidden state -
        for j ∈ 1:number_of_visible_neurons
            IN_v[j] = dot(W[j, :], h) + a[j];
        end
        for j ∈ 1:number_of_visible_neurons
            pᵢ = (1 / (1 + exp(-2 * β * IN_v[j])));
            flag = rand(Bernoulli(pᵢ));
            if (flag == 1)
                v[j] = 1;
            else
                v[j] = -1;
            end
        end

        # draw the hidden state given the new visible state -
        for k ∈ 1:number_of_hidden_neurons
            IN_h[k] = dot(W[:, k], v) + b[k];
        end
        for k ∈ 1:number_of_hidden_neurons
            pᵢ = (1 / (1 + exp(-2 * β * IN_h[k])));
            flag = rand(Bernoulli(pᵢ));
            if (flag == 1)
                h[k] = 1;
            else
                h[k] = -1;
            end
        end

        V[:, t] .= v; # store this visible state
        H[:, t] .= h; # store this hidden state
    end

    # return the states -
    return (V, H);
end

"""
    learn(model::MyRestrictedBoltzmannMachineModel, data::Array{Int64,2}, p::Categorical;
        maxnumberofiterations::Int = 100, T::Int = 100, β::Float64 = 1.0, batchsize::Int = 10,
        η::Float64 = 0.01, tol::Float64 = 1e-6, verbose::Bool = true) -> MyRestrictedBoltzmannMachineModel

Fit a restricted Boltzmann machine to the columns of `data` by contrastive divergence. Each
iteration draws `batchsize` different columns with the distribution `p`. For each column `xₒ`, it
runs `sample(model, xₒ; T = T, β = β)` and moves each parameter by `η` times the positive phase
(from `xₒ` and its first hidden draw) minus the negative phase (from the last visible and hidden
draws).

### Arguments
- `model::MyRestrictedBoltzmannMachineModel`: the starting machine. The function changes its
  arrays `W`, `b`, and `a` in place.
- `data::Array{Int64,2}`: the training patterns, `n × number of patterns`, each entry `-1` or `+1`.
- `p::Categorical`: the probability of drawing each column of `data`.
- `maxnumberofiterations::Int = 100`: the largest number of iterations.
- `T::Int = 100`: the number of sampling steps `k` of contrastive divergence (CD-k).
- `β::Float64 = 1.0`: the inverse temperature.
- `batchsize::Int = 10`: the number of different columns per iteration. It must not exceed the
  number of columns that `p` can draw.
- `η::Float64 = 0.01`: the learning rate.
- `tol::Float64 = 1e-6`: stop early when the largest relative change of `W`, `b`, or `a` in one
  iteration falls below `tol`.
- `verbose::Bool = true`: print the iteration number and the largest relative change.

### Returns
- `MyRestrictedBoltzmannMachineModel`: the fitted machine.
"""
function learn(model::MyRestrictedBoltzmannMachineModel, data::Array{Int64,2}, p::Categorical;
    maxnumberofiterations::Int = 100, T::Int = 100, β::Float64 = 1.0, batchsize::Int = 10, η::Float64 = 0.01,
    tol::Float64 = 1e-6, verbose::Bool = true)::MyRestrictedBoltzmannMachineModel

    # initialize -
    W = model.W; # weight matrix, visible × hidden
    b = model.b; # hidden bias vector
    a = model.a; # visible bias vector
    is_ok_to_stop = false; # true once we reach maxnumberofiterations or the change falls below tol
    counter = 1; # the iteration number

    number_of_visible_neurons = size(W, 1); # n
    number_of_hidden_neurons = size(W, 2); # m

    # main loop: one batch per iteration -
    while (is_ok_to_stop == false)

        # keep the current parameters, to measure the change -
        W_prev = copy(W);
        b_prev = copy(b);
        a_prev = copy(a);

        # draw batchsize different column indices with the distribution p -
        idx_batch_set = Set{Int64}();
        while (length(idx_batch_set) < batchsize)
            push!(idx_batch_set, rand(p)); # a repeated index does not grow the set
        end
        idx_batch_vector = sort(collect(idx_batch_set));

        # update the parameters with each column of the batch -
        for i ∈ eachindex(idx_batch_vector)
            xₒ = data[:, idx_batch_vector[i]]; # the training pattern

            # sample the visible and hidden states, starting from the pattern -
            (v, h) = sample(model, xₒ; T = T, β = β);

            # weights: positive phase minus negative phase -
            for j ∈ 1:number_of_visible_neurons
                for k ∈ 1:number_of_hidden_neurons
                    W[j, k] += η * (xₒ[j] * h[k, 1] - v[j, end] * h[k, end]);
                end
            end

            # hidden biases -
            for k ∈ 1:number_of_hidden_neurons
                b[k] += η * (h[k, 1] - h[k, end]);
            end

            # visible biases -
            for j ∈ 1:number_of_visible_neurons
                a[j] += η * (xₒ[j] - v[j, end]);
            end
        end

        # the largest relative change of the parameters in this iteration -
        ΔW = norm(W .- W_prev) / (norm(W_prev) + eps(Float64));
        Δb = norm(b .- b_prev) / (norm(b_prev) + eps(Float64));
        Δa = norm(a .- a_prev) / (norm(a_prev) + eps(Float64));
        parameter_change = maximum((ΔW, Δb, Δa));

        if (verbose == true)
            println("Iteration: ", counter, ", max parameter change: ", parameter_change);
        end

        # stop at the last iteration, or when the parameters stop changing -
        if ((counter ≥ maxnumberofiterations) || (parameter_change < tol))
            is_ok_to_stop = true;
        else
            counter += 1;
        end
    end

    # return a machine that holds the fitted parameters -
    return build(MyRestrictedBoltzmannMachineModel, (W = W, b = b, a = a));
end

"""
    learn(model::MySimpleBoltzmannMachineModel, X::Matrix{Int};
        η::Float64 = 0.01, β::Float64 = 1.0, T::Int = 10000, N_epochs::Int = 100,
        λ::Float64 = 0.0) -> Tuple{MySimpleBoltzmannMachineModel, Vector{Float64}}

Fit a Boltzmann machine to the patterns in the columns of `X` by gradient ascent on the
log-likelihood. Each epoch draws `T` states with `sample(...)` from a random start, drops the first
half as burn-in, and moves `W` and `b` toward the pattern averages:
`ΔW = η⋅(⟨ssᵀ⟩_data − ⟨ssᵀ⟩_model) − λ⋅W` (made symmetric, with a zero diagonal) and
`Δb = η⋅(⟨s⟩_data − ⟨s⟩_model)`.

### Arguments
- `model::MySimpleBoltzmannMachineModel`: the starting machine. The function changes it in place.
- `X::Matrix{Int}`: the training patterns, `N × m`, each entry `-1` or `+1`.
- `η::Float64 = 0.01`: the learning rate.
- `β::Float64 = 1.0`: the inverse temperature of the sampling.
- `T::Int = 10000`: the number of states drawn in each epoch.
- `N_epochs::Int = 100`: the number of epochs.
- `λ::Float64 = 0.0`: the weight decay. A positive value keeps the weights small, so that the
  machine does not settle on a single state.

### Returns
- `(model, history)`: the fitted machine, and the size (the Frobenius norm) of `ΔW` in each epoch.
"""
function learn(model::MySimpleBoltzmannMachineModel, X::Matrix{Int};
               η::Float64 = 0.01, β::Float64 = 1.0,
               T::Int = 10000, N_epochs::Int = 100,
               λ::Float64 = 0.0)::Tuple{MySimpleBoltzmannMachineModel, Vector{Float64}}

    # initialize -
    n = size(X, 1); # the number of units
    m = size(X, 2); # the number of training patterns
    history = Vector{Float64}(undef, N_epochs); # the size of ΔW in each epoch

    # the averages of the data, computed once -
    C_data = (1/m) * (X * X'); # the pairwise averages ⟨sᵢsⱼ⟩, n × n
    b_data = vec(mean(X, dims=2)); # the single-unit averages ⟨sᵢ⟩

    # main loop: one epoch per pass -
    for e ∈ 1:N_epochs

        # draw T states from a random start, and keep the second half -
        sₒ = rand([-1, 1], n);
        S = sample(model, sₒ; T = T, β = β);
        S_stat = S[:, (T ÷ 2 + 1):end];

        # the averages of the machine -
        m_stat = size(S_stat, 2);
        C_model = (1/m_stat) * (S_stat * S_stat');
        b_model = vec(mean(S_stat, dims=2));

        # the updates, with the weight decay -
        ΔW = η * (C_data - C_model) - λ .* model.W;
        Δb = η * (b_data - b_model);

        # make ΔW symmetric with a zero diagonal -
        ΔW = (ΔW + ΔW') / 2 - diagm(diag(ΔW));

        # apply the updates -
        model.W += ΔW;
        model.b += Δb;

        # record the size of ΔW -
        history[e] = norm(vec(ΔW));
    end

    # return -
    return (model, history);
end
# -- PUBLIC METHODS ABOVE HERE -------------------------------------------------------------------- #
