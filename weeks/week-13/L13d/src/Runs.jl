# L13d: the bioreactor runs of the lab, their inputs and targets, and the score of a forecast.
#
# This file is supplied: you do not change it. It simulates the 50 runs of the fed-batch bioreactor
# that CHEME 5800 L15d used, with the same seeds, splits them into 40 training runs and 10 test
# runs, and scales every column to the range [0, 1] with the bounds of the training runs.
#
# Every emulator in this lab forecasts a whole run from its feed policy and its pump record alone.
# No measurement of the run enters the input. The arrays of a run have the layout
# (channels, hours): one row per input or state, one column per hour 1 to 336.
module L13dRuns

using VLDataScienceMachineLearningPackage # the course package: FedBatchBioreactor, the simulator, and random_order, for the split
using Random # Xoshiro, for the policies, the split, and the noise
using Statistics # mean
using JLD2 # the run file

# the constants and functions that the notebook calls -
export NUMBER_OF_RUNS, NUMBER_OF_TRAINING_RUNS, WARMUP_HOURS;
export build_runs, save_runs, load_runs;
export controls, measured_targets, true_states;
export whole_run_error, final_titer_error, score;

const NUMBER_OF_RUNS = 50; # the number of simulated runs
const NUMBER_OF_TRAINING_RUNS = 40; # the runs that train the emulators; the other 10 test them
const WARMUP_HOURS = 48; # the score skips the first 48 hours, as CHEME 5800 L15d did
const RUN_HOURS = 336.0; # the length of each run (h), 14 days
const STARTING_STATE = [10.0, 0.3, 25.0, 8.0, 0.0, 0.0, 0.0]; # V, X, Glc, Gln, P, Lac, Amm at time zero
const TITER = 5; # the antibody titer is entry 5 of the state

"""
    build_runs() -> NamedTuple

Simulate the 50 runs of the lab, add assay noise, split them, and find the scaling bounds. The
steps are those of CHEME 5800 L15d, with the same seeds, so the runs equal the CHEME 5800 runs:
1. draw 50 feed policies with `Xoshiro(5800)`;
2. simulate each policy for 336 hours, saving the state every hour;
3. shuffle the run numbers with the same generator: the first 40 train, the last 10 test;
4. add 5% relative assay noise to every run with `Xoshiro(5801)`, run by run.

### Returns
The named tuple with the fields
- `states::Vector{Matrix{Float64}}`: the noise-free states of each run, 337 rows (hours 0 to 336) × 7 columns.
- `measurements::Vector{Matrix{Float64}}`: the same states with assay noise.
- `policies::Matrix{Float64}`: the feed policy of each run, 50 rows × 3 columns (`F_max`, `Glc_min`, `Glc_max`).
- `pumps::Vector{Vector{Float64}}`: the fraction of each hour that the pump ran, 336 entries per run.
- `train::Vector{Int}`, `test::Vector{Int}`: the run numbers of the training and test runs, sorted.
- `lower::Vector{Float64}`, `upper::Vector{Float64}`: the smallest and largest measurement of each state over the training runs.
- `policy_lower::Vector{Float64}`, `policy_upper::Vector{Float64}`: the same for the three numbers of the training policies.
"""
function build_runs()::NamedTuple

    # the feed policies, and one simulated run for each -
    rng = Xoshiro(5800); # the policies and the split
    policies = FedBatchBioreactor.sample_policies(rng, NUMBER_OF_RUNS);
    states = Matrix{Float64}[]; # filled below
    pumps = Vector{Float64}[]; # filled below
    for i ∈ 1:NUMBER_OF_RUNS # each run
        p = FedBatchBioreactor.build_parameters(F_max = policies[i, 1], Glc_min = policies[i, 2], Glc_max = policies[i, 3]);
        run = FedBatchBioreactor.simulate(p; s₀ = STARTING_STATE, t_final = RUN_HOURS, Δt_save = 1.0);
        push!(states, run.s);
        push!(pumps, run.pump);
    end

    # the split: shuffle the run numbers -
    order = random_order(rng, NUMBER_OF_RUNS);
    train = sort(order[1:NUMBER_OF_TRAINING_RUNS]);
    test = sort(order[(NUMBER_OF_TRAINING_RUNS + 1):end]);

    # the assay noise, run by run -
    noise = Xoshiro(5801);
    measurements = Matrix{Float64}[]; # filled below
    for i ∈ 1:NUMBER_OF_RUNS # each run
        push!(measurements, FedBatchBioreactor.add_assay_noise(states[i], noise));
    end

    # the scaling bounds of the states, from the training measurements -
    number_of_states = size(states[1], 2);
    lower = fill(Inf, number_of_states);
    upper = fill(-Inf, number_of_states);
    for i ∈ train # each training run
        for j ∈ 1:number_of_states # each state
            lower[j] = min(lower[j], minimum(measurements[i][:, j]));
            upper[j] = max(upper[j], maximum(measurements[i][:, j]));
        end
    end

    # the scaling bounds of the policies, from the training policies -
    policy_lower = zeros(3);
    policy_upper = zeros(3);
    for j ∈ 1:3 # each number of the policy
        policy_lower[j] = minimum(policies[train, j]);
        policy_upper[j] = maximum(policies[train, j]);
    end

    # return -
    return (states = states, measurements = measurements, policies = policies, pumps = pumps,
        train = train, test = test, lower = lower, upper = upper,
        policy_lower = policy_lower, policy_upper = policy_upper);
end

"""
    save_runs(path::String, data::NamedTuple) -> Nothing

Save the runs from the `build_runs(...)` function to a JLD2 file, one plain array per field.

### Arguments
- `path::String`: the file to write.
- `data::NamedTuple`: the runs, from the `build_runs(...)` function.

### Returns
`nothing`.
"""
function save_runs(path::String, data::NamedTuple)::Nothing
    JLD2.save(path, "states", data.states, "measurements", data.measurements, "policies", data.policies,
        "pumps", data.pumps, "train", data.train, "test", data.test, "lower", data.lower, "upper", data.upper,
        "policy_lower", data.policy_lower, "policy_upper", data.policy_upper);
    return nothing;
end

"""
    load_runs(path::String) -> NamedTuple

Load the runs that the `save_runs(...)` function wrote.

### Arguments
- `path::String`: the run file, for example `data/l13d_runs.jld2`.

### Returns
The same named tuple as the `build_runs(...)` function.
"""
function load_runs(path::String)::NamedTuple
    saved = JLD2.load(path); # a Dict from each field name to its array
    return (states = saved["states"], measurements = saved["measurements"], policies = saved["policies"],
        pumps = saved["pumps"], train = saved["train"], test = saved["test"], lower = saved["lower"],
        upper = saved["upper"], policy_lower = saved["policy_lower"], policy_upper = saved["policy_upper"]);
end

"""
    controls(data::NamedTuple, i::Int) -> Matrix{Float64}

The inputs of run `i`: what the operator chose and what the pump did, with no measurement. Each
column is one hour. The rows are the three numbers of the scaled feed policy (the same in every
hour), the fraction of the hour that the pump ran, and that fraction times the scaled `F_max`.

### Arguments
- `data::NamedTuple`: the runs.
- `i::Int`: the run number.

### Returns
The inputs, 5 rows × 336 columns.
"""
function controls(data::NamedTuple, i::Int)::Matrix{Float64}

    # the scaled feed policy of run i -
    policy = FedBatchBioreactor.scale_columns(data.policies[i:i, :], data.policy_lower, data.policy_upper);

    # one column per hour -
    hours = length(data.pumps[i]);
    U = zeros(5, hours);
    for k ∈ 1:hours # each hour
        for j ∈ 1:3 # the feed policy
            U[j, k] = policy[1, j];
        end
        U[4, k] = data.pumps[i][k]; # the fraction of hour k that the pump ran
        U[5, k] = data.pumps[i][k] * policy[1, 1]; # times the scaled feed rate
    end

    # return -
    return U;
end

"""
    measured_targets(data::NamedTuple, i::Int) -> Matrix{Float64}

The scaled measurements of run `i` for hours 1 to 336, the targets that the emulators train on.

### Arguments
- `data::NamedTuple`: the runs.
- `i::Int`: the run number.

### Returns
The targets, 7 rows (one per state) × 336 columns (one per hour).
"""
function measured_targets(data::NamedTuple, i::Int)::Matrix{Float64}
    scaled = FedBatchBioreactor.scale_columns(data.measurements[i], data.lower, data.upper); # 337 × 7
    return Matrix(transpose(scaled[2:end, :])); # hours 1 to 336, one column per hour
end

"""
    true_states(data::NamedTuple, i::Int) -> Matrix{Float64}

The scaled noise-free states of run `i` for hours 1 to 336, which the score compares a forecast with.

### Arguments
- `data::NamedTuple`: the runs.
- `i::Int`: the run number.

### Returns
The states, 7 rows × 336 columns.
"""
function true_states(data::NamedTuple, i::Int)::Matrix{Float64}
    scaled = FedBatchBioreactor.scale_columns(data.states[i], data.lower, data.upper); # 337 × 7
    return Matrix(transpose(scaled[2:end, :])); # hours 1 to 336, one column per hour
end

"""
    whole_run_error(forecast::AbstractMatrix{<:Real}, data::NamedTuple, i::Int) -> Float64

The root mean squared error of a scaled forecast of run `i` against its noise-free states, over
hours 49 to 336. The first 48 hours are left out, as in the score of CHEME 5800 L15d.

### Arguments
- `forecast::AbstractMatrix{<:Real}`: the scaled forecast, 7 rows × 336 columns.
- `data::NamedTuple`: the runs.
- `i::Int`: the run number.

### Returns
The error, in the scaled units, where each state spans `0` to `1` over the training runs.
"""
function whole_run_error(forecast::AbstractMatrix{<:Real}, data::NamedTuple, i::Int)::Float64
    truth = true_states(data, i); # the scaled noise-free states of run i
    first_hour = WARMUP_HOURS + 1; # hour 49
    squared = (forecast[:, first_hour:end] .- truth[:, first_hour:end]) .^ 2; # every state, hours 49 to 336
    return sqrt(mean(squared)); # the root of the mean
end

"""
    final_titer_error(forecast::AbstractMatrix{<:Real}, data::NamedTuple, i::Int) -> Float64

The relative error of the forecast antibody titer of run `i` at hour 336:
`(forecast titer − true titer) / true titer`, in mg/L before the ratio.

### Arguments
- `forecast::AbstractMatrix{<:Real}`: the scaled forecast, 7 rows × 336 columns.
- `data::NamedTuple`: the runs.
- `i::Int`: the run number.

### Returns
The relative error; `0.1` means the forecast is 10% too high.
"""
function final_titer_error(forecast::AbstractMatrix{<:Real}, data::NamedTuple, i::Int)::Float64
    forecast_titer = data.lower[TITER] + forecast[TITER, end] * (data.upper[TITER] - data.lower[TITER]); # mg/L
    true_titer = data.states[i][end, TITER]; # mg/L, at hour 336
    return (forecast_titer - true_titer) / true_titer;
end

"""
    score(forecasts::Vector{<:AbstractMatrix}, data::NamedTuple) -> NamedTuple

The score of an emulator on the 10 test runs: the mean whole-run error, and the mean size of the
final-titer error.

### Arguments
- `forecasts::Vector{<:AbstractMatrix}`: one scaled forecast per test run, in the order of `data.test`.
- `data::NamedTuple`: the runs.

### Returns
The named tuple `(whole_run_error, final_titer_error)`. The function throws an `ArgumentError` when
the number of forecasts differs from the number of test runs.
"""
function score(forecasts::Vector{<:AbstractMatrix}, data::NamedTuple)::NamedTuple

    # one forecast per test run, in the order of data.test -
    if length(forecasts) != length(data.test)
        throw(ArgumentError("the score needs one forecast per test run, in the order of data.test: $(length(data.test)) forecasts, not $(length(forecasts))"));
    end

    # the two errors of each test run -
    errors = Float64[];
    titer_errors = Float64[];
    for (position, i) ∈ enumerate(data.test) # each test run
        push!(errors, whole_run_error(forecasts[position], data, i));
        push!(titer_errors, abs(final_titer_error(forecasts[position], data, i)));
    end

    # the means over the test runs -
    return (whole_run_error = mean(errors), final_titer_error = mean(titer_errors));
end

end # module
