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

# the functions that the notebook calls -
export fit_fixed_linear, forecast;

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

end # module
