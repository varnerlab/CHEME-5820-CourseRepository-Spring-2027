# L13d: the four emulators of the bioreactor, and how each one trains and forecasts.
#
# This file is supplied: you do not change it. The four emulators form a two-by-two comparison:
#
#                          linear output                     nonlinear output
#   fixed LegS memory      the CHEME 5800 L15d model         a feedforward network reads the LegS state
#   learned memory         a learned diagonal S4 model       deep S4: stacked layers with a GELU between them
#
# Every emulator reads the five control inputs of a run (the feed policy and the pump record) and
# forecasts all seven scaled states for hours 1 to 336. The file Runs.jl supplies the runs.
module L13dEmulators

using VLDataScienceMachineLearningPackage # the course package: the LegS model and the S4 models
using ..L13dRuns # the runs, their inputs and targets, and the score (Runs.jl, included first)
using LinearAlgebra # the ridge regression of the readouts
using Statistics # mean
using Random # AbstractRNG
using Flux # Adam, withgradient, gelu, and the checkpoint functions state and loadmodel!
using JLD2 # the checkpoint files

# the types and functions that the notebook calls -
export fit_fixed_linear, forecast;
export MyFixedMemoryNonlinearModel, MyLearnedLinearModel;
export build_fixed_nonlinear, build_learned_linear, build_deep;
export train!, save_model, load_model!, parameter_count;

"""
    fit_fixed_linear(data::NamedTuple; h::Int = 8, δ::Float64 = 1e-4) -> MyMimoLegSHippoModel

Fit the CHEME 5800 L15d model to the training runs: a LegS memory of order `h` for each of the five
inputs, whose matrices stay fixed, and a linear readout `C` fit by ridge regression from the memory
states to the measured targets of every hour.

### Arguments
- `data::NamedTuple`: the runs, from the `load_runs(...)` function.
- `h::Int`: the LegS order of each input, the number of memory states it keeps.
- `δ::Float64`: the ridge regularization parameter.

### Returns
The fitted `MyMimoLegSHippoModel`, with `5 ⋅ h` memory states.
"""
function fit_fixed_linear(data::NamedTuple; h::Int = 8, δ::Float64 = 1e-4)::MyMimoLegSHippoModel

    # the LegS memory, with the bilinear discretization at a step of one hour -
    model = build(MyMimoLegSHippoModel, (h = h, d_in = 5, d_out = 7, Δt = 1.0, discretization = :bilinear));

    # the memory states and the measured targets of every training run, stacked by rows -
    X = zeros(0, 5 * h); # the memory states, one row per hour
    Y = zeros(0, 7); # the scaled measurements, one row per hour
    for i ∈ data.train # each training run
        U = Matrix(transpose(controls(data, i))); # one row per hour, as rollout(...) expects
        X = vcat(X, rollout(model, U));
        Y = vcat(Y, Matrix(transpose(measured_targets(data, i))));
    end

    # the ridge regression of the readout C -
    fit_readout!(model, X, Y; δ = δ);

    # return -
    return model;
end

"""
    forecast(model::MyMimoLegSHippoModel, data::NamedTuple, i::Int) -> Matrix{Float64}

Forecast run `i` with the fixed LegS memory and its linear readout, from the controls alone.

### Arguments
- `model::MyMimoLegSHippoModel`: the model, from the `fit_fixed_linear(...)` function.
- `data::NamedTuple`: the runs.
- `i::Int`: the run number.

### Returns
The scaled forecast, 7 rows × 336 columns.
"""
function forecast(model::MyMimoLegSHippoModel, data::NamedTuple, i::Int)::Matrix{Float64}
    X = rollout(model, Matrix(transpose(controls(data, i)))); # the memory states, one row per hour
    return Matrix(transpose(X * transpose(model.C))); # one column per hour
end

# -- THE FIXED LEGS MEMORY WITH A NONLINEAR OUTPUT ------------------------------------------------- #
"""
    MyFixedMemoryNonlinearModel

The fixed LegS memory of the CHEME 5800 L15d model, read by a linear map plus a feedforward
network. The readout of a memory state `x` is `C x + W3 gelu(W2 gelu(W1 x + b1) + b2)`. The
memory matrices `Ā` and `B̄` never change; training changes only the readout.

### Fields
- `Ā::Matrix{Float32}`, `B̄::Matrix{Float32}`: the fixed LegS memory, from the `fit_fixed_linear(...)` model.
- `C::Matrix{Float32}`: the linear part of the readout, 7 × the number of memory states.
- `W1`, `b1`, `W2`, `b2`, `W3`: the feedforward network, with two hidden layers of `width` units.
"""
struct MyFixedMemoryNonlinearModel
    Ā::Matrix{Float32} # the fixed state matrix of the memory
    B̄::Matrix{Float32} # the fixed input matrix of the memory
    C::Matrix{Float32} # the linear readout (7 × states)
    W1::Matrix{Float32} # the first hidden layer (width × states)
    b1::Vector{Float32}
    W2::Matrix{Float32} # the second hidden layer (width × width)
    b2::Vector{Float32}
    W3::Matrix{Float32} # the output layer of the network (7 × width)
end
Flux.@layer MyFixedMemoryNonlinearModel trainable = (C, W1, b1, W2, b2, W3)

"""
    build_fixed_nonlinear(fixed::MyMimoLegSHippoModel; width::Int = 64, rng::AbstractRNG) -> MyFixedMemoryNonlinearModel

Start the fixed-memory model with a nonlinear output from the fitted CHEME 5800 model. The linear
readout `C` is a copy of the ridge fit, the hidden layers start with Glorot uniform weights, and
the output layer `W3` starts at zero, so the new model starts with the forecasts of the linear
one, up to the rounding of the copy to Float32.

### Arguments
- `fixed::MyMimoLegSHippoModel`: the model from the `fit_fixed_linear(...)` function.
- `width::Int`: the number of units in each hidden layer.
- `rng::AbstractRNG`: the random number generator, for example `Xoshiro(1)`.

### Returns
A `MyFixedMemoryNonlinearModel`.
"""
function build_fixed_nonlinear(fixed::MyMimoLegSHippoModel; width::Int = 64, rng::AbstractRNG)::MyFixedMemoryNonlinearModel
    states = size(fixed.Ā, 1); # the number of memory states
    outputs = size(fixed.C, 1); # the number of states of the reactor
    return MyFixedMemoryNonlinearModel(Float32.(fixed.Ā), Float32.(fixed.B̄), Float32.(fixed.C), # the fixed memory and the ridge readout
        Flux.glorot_uniform(rng, width, states), zeros(Float32, width), # the first hidden layer
        Flux.glorot_uniform(rng, width, width), zeros(Float32, width), # the second hidden layer
        zeros(Float32, outputs, width)); # the output layer, at zero
end

"""
    memory_states(model::MyFixedMemoryNonlinearModel, U::AbstractArray{Float32,3}) -> Array{Float32,3}

Step the fixed LegS memory over a batch of input sequences: `x_k = Ā x_{k-1} + B̄ u_k` from `x_0 = 0`.

### Arguments
- `model::MyFixedMemoryNonlinearModel`: the model.
- `U::AbstractArray{Float32,3}`: the inputs, size `(5, L, batch)`.

### Returns
The memory states, size `(states, L, batch)`.
"""
function memory_states(model::MyFixedMemoryNonlinearModel, U::AbstractArray{Float32,3})::Array{Float32,3}
    (inputs, L, batch) = size(U); # the number of inputs, steps, and sequences
    X = zeros(Float32, size(model.Ā, 1), L, batch); # filled below
    for b ∈ 1:batch # each sequence
        x = zeros(Float32, size(model.Ā, 1)); # the state before the first step
        for k ∈ 1:L # each step
            x = model.Ā * x + model.B̄ * U[:, k, b]; # one step of the memory
            X[:, k, b] = x; # the state after step k
        end
    end
    return X;
end

"""
    readout(model::MyFixedMemoryNonlinearModel, X::AbstractArray{Float32,3}) -> Array{Float32,3}

The forecasts from the memory states: `C x + W3 gelu(W2 gelu(W1 x + b1) + b2)` at every step.

### Arguments
- `model::MyFixedMemoryNonlinearModel`: the model.
- `X::AbstractArray{Float32,3}`: the memory states, size `(states, L, batch)`.

### Returns
The scaled forecasts, size `(7, L, batch)`.
"""
function readout(model::MyFixedMemoryNonlinearModel, X::AbstractArray{Float32,3})::Array{Float32,3}
    (states, L, batch) = size(X);
    flat = reshape(X, states, L * batch); # one column per step of every sequence
    hidden = gelu.(model.W2 * gelu.(model.W1 * flat .+ model.b1) .+ model.b2); # the feedforward network
    Ŷ = model.C * flat .+ model.W3 * hidden; # the linear part plus the network
    return reshape(Ŷ, size(model.C, 1), L, batch);
end

# -- THE LEARNED DIAGONAL MEMORY WITH A LINEAR OUTPUT ---------------------------------------------- #
"""
    MyLearnedLinearModel

A learned diagonal state space memory with a linear output: the CHEME 5800 model with `A`, `B`,
and the step `Δ` learned. Each of the five inputs drives its own diagonal memory of `modes`
complex modes. The output at each hour is `W [Re x; Im x] + D u + b`, a linear map of every
memory state and of the input.

### Fields
- `memory::MyDiagonalStateSpaceLayer{Float32}`: the memory, with 5 channels; its `Cr`, `Ci`, and `D` fields are not used.
- `W::Matrix{Float32}`: the readout of the memory states, 7 × `2 ⋅ modes ⋅ 5`.
- `D::Matrix{Float32}`: the readout of the inputs, 7 × 5.
- `b::Vector{Float32}`: the bias, 7 entries.
"""
struct MyLearnedLinearModel
    memory::MyDiagonalStateSpaceLayer{Float32} # one diagonal memory per input
    W::Matrix{Float32} # the readout of the memory states
    D::Matrix{Float32} # the readout of the inputs
    b::Vector{Float32} # the bias
end
Flux.@layer MyLearnedLinearModel

"""
    repeat_inputs(U::AbstractArray{Float32,3}, modes::Int) -> Array{Float32,3}

Repeat each input channel `modes` times, so that row `(c - 1) ⋅ modes + n` holds input `c`. The
state of mode `n` of input `c` is the causal convolution of that row with its state kernel.

### Arguments
- `U::AbstractArray{Float32,3}`: the inputs, size `(inputs, L, batch)`.
- `modes::Int`: the number of modes of each input.

### Returns
The repeated inputs, size `(inputs ⋅ modes, L, batch)`.
"""
function repeat_inputs(U::AbstractArray{Float32,3}, modes::Int)::Array{Float32,3}
    (inputs, L, batch) = size(U);
    repeated = repeat(reshape(U, 1, inputs, L, batch), modes, 1, 1, 1); # (modes, inputs, L, batch)
    return reshape(repeated, modes * inputs, L, batch);
end

"""
    learned_memory_features(model::MyLearnedLinearModel, repeated::AbstractArray{Float32,3}) -> Matrix{Float32}

The real and imaginary parts of every memory state at every step, as the rows of a matrix.

### Arguments
- `model::MyLearnedLinearModel`: the model.
- `repeated::AbstractArray{Float32,3}`: the inputs from the `repeat_inputs(...)` function.

### Returns
A matrix with `2 ⋅ modes ⋅ inputs` rows and one column per step of every sequence.
"""
function learned_memory_features(model::MyLearnedLinearModel, repeated::AbstractArray{Float32,3})::Matrix{Float32}
    (rows, L, batch) = size(repeated);
    (real_kernel, imaginary_kernel) = state_kernels(model.memory, L); # each (L, modes ⋅ inputs)
    real_states = causal_convolution(real_kernel, repeated); # (modes ⋅ inputs, L, batch)
    imaginary_states = causal_convolution(imaginary_kernel, repeated);
    return vcat(reshape(real_states, rows, L * batch), reshape(imaginary_states, rows, L * batch));
end

"""
    build_learned_linear(data::NamedTuple; modes::Int = 4, rng::AbstractRNG) -> MyLearnedLinearModel

Start the learned-memory model with a linear output. The memory starts at the normal part of the
LegS matrix, with steps between `0.01` and `1` hour. The readout starts at the ridge regression
fit (`δ = 1e-4`) of the measured targets on the starting memory states and the inputs of the
training runs, so that training starts from the best linear readout of the starting memory.

### Arguments
- `data::NamedTuple`: the runs.
- `modes::Int`: the number of complex modes of each input.
- `rng::AbstractRNG`: the random number generator, for example `Xoshiro(1)`.

### Returns
A `MyLearnedLinearModel`.
"""
function build_learned_linear(data::NamedTuple; modes::Int = 4, rng::AbstractRNG)::MyLearnedLinearModel

    # the memory, and a readout of zeros for now -
    memory = build(MyDiagonalStateSpaceLayer, (channels = 5, modes = modes, Δ_min = 0.01, Δ_max = 1.0, rng = rng, precision = Float32));
    model = MyLearnedLinearModel(memory, zeros(Float32, 7, 2 * modes * 5), zeros(Float32, 7, 5), zeros(Float32, 7));

    # the starting memory states and the inputs of the training runs, one row per hour -
    (U, Y) = training_arrays(data);
    (inputs, L, batch) = size(U);
    features = learned_memory_features(model, repeat_inputs(U, modes)); # (2 ⋅ modes ⋅ 5, L ⋅ batch)
    Z = Float64.(hcat(transpose(features), transpose(reshape(U, inputs, L * batch)), ones(L * batch)));
    targets = Float64.(transpose(reshape(Y, 7, L * batch)));

    # the ridge regression of W, D, and b together -
    Θ = (transpose(Z) * Z + 1e-4 * I) \ (transpose(Z) * targets);
    rows = size(features, 1);
    model.W .= Float32.(transpose(Θ[1:rows, :]));
    model.D .= Float32.(transpose(Θ[(rows + 1):(rows + inputs), :]));
    model.b .= Float32.(Θ[end, :]);

    # return -
    return model;
end

# -- THE DEEP S4 MODEL ------------------------------------------------------------------------------ #
"""
    build_deep(; width::Int = 32, modes::Int = 8, layers::Int = 2, rng::AbstractRNG) -> MyDeepStateSpaceModel{Float32}

Start the deep S4 model of the lab: `layers` diagonal state space layers of `width` channels, each
with `modes` complex modes, stacked with a GELU between them. The steps start between `0.01` and
`1` hour. The model reads the 5 inputs and forecasts the 7 states.

### Arguments
- `width::Int`: the number of channels of each layer.
- `modes::Int`: the number of complex modes of each channel.
- `layers::Int`: the number of stacked layers.
- `rng::AbstractRNG`: the random number generator, for example `Xoshiro(1)`.

### Returns
A `MyDeepStateSpaceModel{Float32}`.
"""
function build_deep(; width::Int = 32, modes::Int = 8, layers::Int = 2, rng::AbstractRNG)::MyDeepStateSpaceModel{Float32}
    return build(MyDeepStateSpaceModel, (inputs = 5, outputs = 7, width = width, modes = modes, layers = layers,
        Δ_min = 0.01, Δ_max = 1.0, rng = rng, precision = Float32));
end

# -- FORECASTS --------------------------------------------------------------------------------------- #
"""
    forecast(model, data::NamedTuple, i::Int) -> Matrix{Float32}

Forecast run `i` from its controls alone, with one of the three trained emulators.

### Arguments
- `model`: a `MyFixedMemoryNonlinearModel`, a `MyLearnedLinearModel`, or a `MyDeepStateSpaceModel{Float32}`.
- `data::NamedTuple`: the runs.
- `i::Int`: the run number.

### Returns
The scaled forecast, 7 rows × 336 columns.
"""
function forecast(model::MyFixedMemoryNonlinearModel, data::NamedTuple, i::Int)::Matrix{Float32}
    U = reshape(Float32.(controls(data, i)), 5, :, 1); # one sequence
    return readout(model, memory_states(model, U))[:, :, 1];
end

function forecast(model::MyLearnedLinearModel, data::NamedTuple, i::Int)::Matrix{Float32}
    U = reshape(Float32.(controls(data, i)), 5, :, 1); # one sequence
    return predict(model, (repeat_inputs(U, size(model.memory.a, 1)), U))[:, :, 1];
end

function forecast(model::MyDeepStateSpaceModel{Float32}, data::NamedTuple, i::Int)::Matrix{Float32}
    U = reshape(Float32.(controls(data, i)), 5, :, 1); # one sequence
    return model(U)[:, :, 1];
end

# -- TRAINING ---------------------------------------------------------------------------------------- #
"""
    training_arrays(data::NamedTuple) -> Tuple{Array{Float32,3}, Array{Float32,3}}

The controls and the measured targets of the 40 training runs, as Float32 batches.

### Arguments
- `data::NamedTuple`: the runs.

### Returns
The tuple `(U, Y)`: the inputs, size `(5, 336, 40)`, and the scaled measurements, size `(7, 336, 40)`.
"""
function training_arrays(data::NamedTuple)::Tuple{Array{Float32,3}, Array{Float32,3}}
    batch = length(data.train); # one sequence per training run
    U = zeros(Float32, 5, length(data.pumps[1]), batch); # the inputs, filled below
    Y = zeros(Float32, 7, length(data.pumps[1]), batch); # the targets, filled below
    for (b, i) ∈ enumerate(data.train) # each training run
        U[:, :, b] = Float32.(controls(data, i)); # its five inputs
        Y[:, :, b] = Float32.(measured_targets(data, i)); # its seven scaled measurements
    end
    return (U, Y);
end

"""
    training_inputs(model, U::Array{Float32,3})

What each emulator reads during training, computed once: the fixed memory states for the
fixed-memory model, the repeated inputs and the inputs for the learned linear model, and the
inputs themselves for the deep S4 model.

### Arguments
- `model`: the emulator.
- `U::Array{Float32,3}`: the inputs of the training runs, size `(5, 336, 40)`.

### Returns
The inputs that the `predict(...)` function of that emulator reads.
"""
function training_inputs(model::MyFixedMemoryNonlinearModel, U::Array{Float32,3})
    return memory_states(model, U); # the memory never changes, so its states are computed once
end

function training_inputs(model::MyLearnedLinearModel, U::Array{Float32,3})
    return (repeat_inputs(U, size(model.memory.a, 1)), U);
end

function training_inputs(model::MyDeepStateSpaceModel{Float32}, U::Array{Float32,3})
    return U;
end

"""
    predict(model, inputs) -> Array{Float32,3}

The scaled forecasts of an emulator from the inputs that the `training_inputs(...)` function gives it.

### Arguments
- `model`: the emulator.
- `inputs`: the inputs from the `training_inputs(...)` function.

### Returns
The scaled forecasts, size `(7, L, batch)`.
"""
function predict(model::MyFixedMemoryNonlinearModel, inputs)
    return readout(model, inputs); # the inputs are the fixed memory states
end

function predict(model::MyLearnedLinearModel, inputs)
    (repeated, U) = inputs; # the repeated inputs for the memory, and the inputs themselves
    (channels, L, batch) = size(U);
    Ŷ = model.W * learned_memory_features(model, repeated) .+ model.D * reshape(U, channels, L * batch) .+ model.b; # W [Re x; Im x] + D u + b
    return reshape(Ŷ, size(model.W, 1), L, batch); # one forecast per step of every sequence
end

function predict(model::MyDeepStateSpaceModel{Float32}, inputs)
    return model(inputs); # the deep S4 model reads the inputs directly
end

"""
    emulator_loss(model, inputs, Y::Array{Float32,3}) -> Float32

The mean squared error between the forecasts of an emulator and the scaled measurements, over
every state, hour, and training run.

### Arguments
- `model`: the emulator.
- `inputs`: the inputs from the `training_inputs(...)` function.
- `Y::Array{Float32,3}`: the scaled measurements of the training runs, size `(7, 336, 40)`.

### Returns
The loss.
"""
function emulator_loss(model, inputs, Y::Array{Float32,3})
    return mean(abs2, predict(model, inputs) .- Y); # the mean squared error over every entry
end

"""
    train!(model, data::NamedTuple; iterations::Int, η::Float64) -> Vector{Float32}

Train an emulator with full-batch Adam on the 40 training runs. Each iteration computes the loss
on every training run and changes every trainable parameter once. The function converts the data
to Float32 once, before the first iteration.

### Arguments
- `model`: a `MyFixedMemoryNonlinearModel`, a `MyLearnedLinearModel`, or a `MyDeepStateSpaceModel{Float32}`; the function changes its parameters.
- `data::NamedTuple`: the runs.
- `iterations::Int`: the number of Adam steps.
- `η::Float64`: the learning rate of Adam.

### Returns
The loss before each step, one entry per iteration.
"""
function train!(model, data::NamedTuple; iterations::Int, η::Float64)::Vector{Float32}

    # the data, once -
    (U, Y) = training_arrays(data);
    inputs = training_inputs(model, U);

    # full-batch Adam -
    state = Flux.setup(Adam(η), model);
    losses = Float32[];
    for iteration ∈ 1:iterations # each step
        (value, gradients) = Flux.withgradient(emulator_loss, model, inputs, Y);
        Flux.update!(state, model, gradients[1]);
        push!(losses, value);
    end

    # return -
    return losses;
end

"""
    parameter_count(model) -> Int

The number of parameters of an emulator that training changes. For the learned linear model, the
count leaves out the `Cr`, `Ci`, and `D` fields of the memory, because the model's own readouts
`W` and `D` take their place.

### Arguments
- `model`: the emulator.

### Returns
The number of parameters that training changes.
"""
function parameter_count(model)::Int
    return sum(length, Flux.trainables(model)); # every array that training changes
end

function parameter_count(model::MyLearnedLinearModel)::Int
    memory = model.memory;
    count = length(memory.a) + length(memory.ω) + length(memory.Br) + length(memory.Bi) + length(memory.logΔ); # the memory, without its unused Cr, Ci, and D
    return count + length(model.W) + length(model.D) + length(model.b); # and the readout
end

"""
    save_model(path::String, model; seconds::Float64, losses::Vector{Float32}) -> Nothing

Save the parameters of an emulator with `Flux.state(...)`, together with its training time and losses.

### Arguments
- `path::String`: the checkpoint file.
- `model`: the emulator.
- `seconds::Float64`: the training time.
- `losses::Vector{Float32}`: the loss of each training iteration.

### Returns
`nothing`.
"""
function save_model(path::String, model; seconds::Float64, losses::Vector{Float32})::Nothing
    JLD2.save(path, "model_state", Flux.state(model), "seconds", seconds, "losses", losses);
    return nothing;
end

"""
    load_model!(model, path::String)

Load the parameters of a checkpoint into an emulator of the same settings, and return the emulator.

### Arguments
- `model`: an emulator built with the same settings as the saved one.
- `path::String`: the checkpoint file.

### Returns
The same `model`, now holding the saved parameters.
"""
function load_model!(model, path::String)
    Flux.loadmodel!(model, JLD2.load(path, "model_state"));
    return model;
end

end # module
