# L13d: the reactor batches of the lab, their inputs and targets, and the score of a forecast.
#
# This file is supplied: you do not change it. It simulates 60 batches of the Chylla-Haase
# polymerization reactor, splits them into 48 training batches and 12 test batches, and scales every
# signal to the range [0, 1] with the bounds of the training batches.
#
# Every emulator in this lab forecasts a whole batch from its record alone: the monomer feed rate the
# operator scheduled, the temperature the operator asked for, the temperature of the room, how fouled
# the reactor wall was, and the impurity the laboratory later reported for that lot of monomer. No
# measurement of the batch enters the input. The plant records every signal every ten seconds, so a
# batch of 200 minutes is 1200 steps long. The arrays of a batch have the layout (channels, steps):
# one row per input or signal, one column per step 1 to 1200.
module L13dRuns

using VLDataScienceMachineLearningPackage # the course package: ChyllaHaaseReactor, the simulator, and random_order, for the split
using Random # Xoshiro, for the conditions, the schedules, the split, and the noise
using Statistics # mean
using JLD2 # the batch file

# the constants and functions that the notebook calls -
export NUMBER_OF_RUNS, NUMBER_OF_TRAINING_RUNS, WARMUP_STEPS, RUN_STEPS, RUN_MINUTES, SAVE_MINUTES;
export NUMBER_OF_INPUTS, NUMBER_OF_SIGNALS, SIGNAL_NAMES, REACTOR_TEMPERATURE;
export build_runs, save_runs, load_runs;
export controls, measured_targets, true_signals;
export whole_run_error, temperature_error, peak_deviation_error, peak_deviation, score;

const NUMBER_OF_RUNS = 60; # the number of simulated batches
const NUMBER_OF_TRAINING_RUNS = 48; # the batches that train the emulators; the other 12 test them
const RUN_MINUTES = 200; # the length of each batch (min)
const SAVE_MINUTES = 1/6; # the plant records every signal every ten seconds (min)
const RUN_STEPS = 1200; # the recorded steps of each batch, 200 minutes at ten seconds a step
const WARMUP_STEPS = 180; # the score skips the heat-up, the first 30 minutes, which every batch shares
const NUMBER_OF_INPUTS = 5; # the feed rate, the temperature asked for, the temperature of the room,
                            # the fouling of the wall, and the impurity of the monomer
const NUMBER_OF_SIGNALS = 3; # the three temperatures the emulators forecast
const SIGNAL_NAMES = ["reactor temperature", "jacket inlet", "jacket outlet"];
const REACTOR_TEMPERATURE = 1; # the reactor temperature is row 1 of the signals

"""
    build_runs() -> NamedTuple

Simulate the 60 batches of the lab, add sensor noise, split them, and find the scaling bounds:
1. draw the conditions of the 60 batches with `Xoshiro(5820)`: the impurity of the monomer, the
   batch number since the last cleaning, and the season;
2. draw a monomer feed schedule for each batch with the same generator: a charge between 25 and
   50 kg, a span between 60 and 160 minutes, and a rate that is flat, rising, or falling;
3. simulate each batch for 200 minutes, recording the signals every ten seconds;
4. shuffle the batch numbers with the same generator: the first 48 train, the last 12 test;
5. add sensor noise to the measured signals of every batch with `Xoshiro(5821)`, batch by batch.

### Returns
The named tuple with the fields
- `signals::Vector{Matrix{Float64}}`: the noise-free signals of each batch, 1201 rows (step 0 to step 1200) × 3 columns.
- `measurements::Vector{Matrix{Float64}}`: the same signals with sensor noise.
- `feeds::Vector{Vector{Float64}}`: the monomer feed rate of each minute of each batch (kg/s).
- `conditions::Matrix{Float64}`: the conditions of each batch, 60 rows × 3 columns (the impurity, the batch number, the season).
- `setpoints::Vector{Vector{Float64}}`: the temperature the operator asked for at each recorded step (K).
- `ambients::Vector{Float64}`: the temperature of the room of each batch (K).
- `train::Vector{Int}`, `test::Vector{Int}`: the batch numbers of the training and test batches, sorted.
- `lower::Vector{Float64}`, `upper::Vector{Float64}`: the smallest and largest measurement of each signal over the training batches.
- `input_lower::Vector{Float64}`, `input_upper::Vector{Float64}`: the same for the five inputs of the training batches.
"""
function build_runs()::NamedTuple

    # the conditions of the batches, and one simulated batch for each -
    rng = Xoshiro(5820); # the conditions, the schedules, and the split
    conditions = ChyllaHaaseReactor.sample_conditions(rng, NUMBER_OF_RUNS);
    signals = Matrix{Float64}[]; # filled below
    feeds = Vector{Float64}[]; # filled below
    setpoints = Vector{Float64}[]; # filled below
    ambients = Float64[]; # filled below
    for i ∈ 1:NUMBER_OF_RUNS # each batch

        # the parameters of this batch -
        p = ChyllaHaaseReactor.build_parameters(impurity = conditions[i, 1],
            batch = Int(conditions[i, 2]), season = conditions[i, 3] == 1.0 ? :winter : :summer);

        # the feed schedule of this batch: a charge, a span, and a shape -
        charge = 25.0 + 25.0 * rand(rng); # the monomer the pump delivers over the batch (kg)
        span = 60 + round(Int, 100 * rand(rng)); # the minutes over which it delivers that monomer
        shape = rand(rng); # which of the three shapes the rate follows
        weights = zeros(RUN_MINUTES); # the shape of the rate, minute by minute
        for k ∈ 31:min(RUN_MINUTES, 30 + span) # each minute of the feed, which starts after the heat-up
            fraction = (k - 30) / span; # how far through the feed this minute is
            if shape < 1/3 # a flat rate
                weights[k] = 1.0;
            elseif shape < 2/3 # a rate that rises through the feed
                weights[k] = fraction;
            else # a rate that falls through the feed
                weights[k] = 1.0 - fraction;
            end
        end
        feed = weights .* (charge / (60.0 * sum(weights))); # the rates that deliver the charge (kg/s)

        # simulate this batch -
        run = ChyllaHaaseReactor.simulate(p; feed_schedule = feed, minutes = Float64(RUN_MINUTES),
            Δt_save = SAVE_MINUTES);

        # keep the three temperatures, the plan, and the temperature of the room. The plant also
        # records the valve position, which this lab does not forecast: the valve answers a tiny
        # temperature error with a large move, so the plan says almost nothing about it -
        measured = hcat(run.T, run.jacket_inlet, run.jacket_outlet);
        push!(signals, measured);
        push!(feeds, feed);
        push!(setpoints, run.setpoint);
        push!(ambients, p.ambient_temperature);
    end

    # the split: shuffle the batch numbers -
    order = random_order(rng, NUMBER_OF_RUNS);
    train = sort(order[1:NUMBER_OF_TRAINING_RUNS]);
    test = sort(order[(NUMBER_OF_TRAINING_RUNS + 1):end]);

    # the sensor noise, batch by batch. The temperature sensors read to about a tenth of a kelvin,
    # and the valve position to about a tenth of a percent -
    noise = Xoshiro(5821);
    measurements = Matrix{Float64}[]; # filled below
    for i ∈ 1:NUMBER_OF_RUNS # each batch
        push!(measurements, ChyllaHaaseReactor.add_sensor_noise(signals[i], noise; sd = 0.1));
    end

    # the scaling bounds of the signals, from the training measurements -
    lower = fill(Inf, NUMBER_OF_SIGNALS);
    upper = fill(-Inf, NUMBER_OF_SIGNALS);
    for i ∈ train # each training batch
        for j ∈ 1:NUMBER_OF_SIGNALS # each signal
            lower[j] = min(lower[j], minimum(measurements[i][:, j]));
            upper[j] = max(upper[j], maximum(measurements[i][:, j]));
        end
    end

    # the scaling bounds of the inputs, from the training batches -
    input_lower = fill(Inf, NUMBER_OF_INPUTS);
    input_upper = fill(-Inf, NUMBER_OF_INPUTS);
    for i ∈ train # each training batch
        input_lower[1] = min(input_lower[1], minimum(feeds[i]));
        input_upper[1] = max(input_upper[1], maximum(feeds[i]));
        input_lower[2] = min(input_lower[2], minimum(setpoints[i]));
        input_upper[2] = max(input_upper[2], maximum(setpoints[i]));
        input_lower[3] = min(input_lower[3], ambients[i]);
        input_upper[3] = max(input_upper[3], ambients[i]);
        input_lower[4] = min(input_lower[4], conditions[i, 2]);
        input_upper[4] = max(input_upper[4], conditions[i, 2]);
        input_lower[5] = min(input_lower[5], conditions[i, 1]);
        input_upper[5] = max(input_upper[5], conditions[i, 1]);
    end

    # return -
    return (signals = signals, measurements = measurements, feeds = feeds, conditions = conditions,
        setpoints = setpoints, ambients = ambients, train = train, test = test,
        lower = lower, upper = upper, input_lower = input_lower, input_upper = input_upper);
end

"""
    save_runs(path::String, data::NamedTuple) -> Nothing

Save the batches from the `build_runs(...)` function to a JLD2 file, one plain array per field.

### Arguments
- `path::String`: the file to write.
- `data::NamedTuple`: the batches, from the `build_runs(...)` function.

### Returns
`nothing`.
"""
function save_runs(path::String, data::NamedTuple)::Nothing
    JLD2.save(path, "signals", data.signals, "measurements", data.measurements, "feeds", data.feeds,
        "conditions", data.conditions, "setpoints", data.setpoints, "ambients", data.ambients,
        "train", data.train, "test", data.test, "lower", data.lower, "upper", data.upper,
        "input_lower", data.input_lower, "input_upper", data.input_upper);
    return nothing;
end

"""
    load_runs(path::String) -> NamedTuple

Load the batches that the `save_runs(...)` function wrote.

### Arguments
- `path::String`: the batch file, for example `data/l13d_runs.jld2`.

### Returns
The same named tuple as the `build_runs(...)` function.
"""
function load_runs(path::String)::NamedTuple
    saved = JLD2.load(path); # a Dict from each field name to its array
    return (signals = saved["signals"], measurements = saved["measurements"], feeds = saved["feeds"],
        conditions = saved["conditions"], setpoints = saved["setpoints"], ambients = saved["ambients"],
        train = saved["train"], test = saved["test"], lower = saved["lower"], upper = saved["upper"],
        input_lower = saved["input_lower"], input_upper = saved["input_upper"]);
end

"""
    controls(data::NamedTuple, i::Int) -> Matrix{Float64}

The inputs of batch `i`: the record of the batch, with no measurement in it. Each column is one
step of ten seconds. Row 1 is the scaled monomer feed rate, row 2 is the scaled temperature the operator asked
for, row 3 is the scaled temperature of the room, row 4 is the scaled fouling of the reactor wall,
and row 5 is the scaled impurity of the monomer. Rows 3 to 5 are the same at every step, because
they do not change during a batch.

### Arguments
- `data::NamedTuple`: the batches.
- `i::Int`: the batch number.

### Returns
The inputs, 5 rows × 1200 columns.
"""
function controls(data::NamedTuple, i::Int)::Matrix{Float64}

    # one column per minute -
    U = zeros(NUMBER_OF_INPUTS, RUN_STEPS);
    # the value of each input at each step, before the scaling. The pump holds one rate for a whole
    # minute, so six steps in a row read the same feed rate -
    for k ∈ 1:RUN_STEPS # each step
        this_minute = min(RUN_MINUTES, floor(Int, k * SAVE_MINUTES) + 1); # the minute step k falls in
        U[1, k] = data.feeds[i][this_minute]; # the monomer feed rate of that minute (kg/s)
        U[2, k] = data.setpoints[i][k + 1]; # the temperature asked for at step k (K)
        U[3, k] = data.ambients[i]; # the temperature of the room (K)
        U[4, k] = data.conditions[i, 2]; # the batch number since the last cleaning, which sets the fouling
        U[5, k] = data.conditions[i, 1]; # the impurity of this lot of monomer
    end

    # scale each row to the range zero to one with the bounds of the training batches -
    for j ∈ 1:NUMBER_OF_INPUTS # each input
        width = data.input_upper[j] - data.input_lower[j]; # the range of input j
        for k ∈ 1:RUN_STEPS # each step
            U[j, k] = width > 0.0 ? (U[j, k] - data.input_lower[j]) / width : 0.0;
        end
    end

    # return -
    return U;
end

"""
    measured_targets(data::NamedTuple, i::Int) -> Matrix{Float64}

The scaled measurements of batch `i` for steps 1 to 1200, the targets that the emulators train on.

### Arguments
- `data::NamedTuple`: the batches.
- `i::Int`: the batch number.

### Returns
The targets, 3 rows (one per signal) × 1200 columns (one per step).
"""
function measured_targets(data::NamedTuple, i::Int)::Matrix{Float64}
    scaled = ChyllaHaaseReactor.scale_columns(data.measurements[i], data.lower, data.upper); # 1201 × 3
    return Matrix(transpose(scaled[2:end, :])); # steps 1 to 1200, one column per step
end

"""
    true_signals(data::NamedTuple, i::Int) -> Matrix{Float64}

The scaled noise-free signals of batch `i` for steps 1 to 1200, which the score compares a forecast
with.

### Arguments
- `data::NamedTuple`: the batches.
- `i::Int`: the batch number.

### Returns
The signals, 3 rows × 1200 columns.
"""
function true_signals(data::NamedTuple, i::Int)::Matrix{Float64}
    scaled = ChyllaHaaseReactor.scale_columns(data.signals[i], data.lower, data.upper); # 1201 × 3
    return Matrix(transpose(scaled[2:end, :])); # steps 1 to 1200, one column per step
end

"""
    whole_run_error(forecast::AbstractMatrix{<:Real}, data::NamedTuple, i::Int) -> Float64

The root mean squared error of a scaled forecast of batch `i` against its noise-free signals, over
the steps after the heat-up. The heat-up is left out, because every batch heats up the same way.

### Arguments
- `forecast::AbstractMatrix{<:Real}`: the scaled forecast, 3 rows × 1200 columns.
- `data::NamedTuple`: the batches.
- `i::Int`: the batch number.

### Returns
The error, in the scaled units, where each signal spans `0` to `1` over the training batches.
"""
function whole_run_error(forecast::AbstractMatrix{<:Real}, data::NamedTuple, i::Int)::Float64
    truth = true_signals(data, i); # the scaled noise-free signals of batch i
    first_step = WARMUP_STEPS + 1; # the first step after the heat-up
    squared = (forecast[:, first_step:end] .- truth[:, first_step:end]) .^ 2; # every signal
    return sqrt(mean(squared)); # the root of the mean
end

"""
    peak_deviation(temperature::AbstractVector{<:Real}, setpoint::AbstractVector{<:Real}) -> Float64

The largest distance between the reactor temperature and the temperature the operator asked for,
over the steps after the heat-up. This is the number the operator watches, because Chylla and Haase
require the reactor to hold 0.6 K of the setpoint.

### Arguments
- `temperature::AbstractVector{<:Real}`: the reactor temperature at each step 1 to 1200 (K).
- `setpoint::AbstractVector{<:Real}`: the temperature asked for at each step 1 to 1200 (K).

### Returns
The largest distance (K).
"""
function peak_deviation(temperature::AbstractVector{<:Real}, setpoint::AbstractVector{<:Real})::Float64
    largest = 0.0; # the largest distance so far
    for k ∈ (WARMUP_STEPS + 1):length(temperature) # each step after the heat-up
        largest = max(largest, abs(temperature[k] - setpoint[k])); # the distance at step k
    end
    return largest;
end

"""
    temperature_error(forecast::AbstractMatrix{<:Real}, data::NamedTuple, i::Int) -> Float64

The root mean squared error of the forecast reactor temperature of batch `i`, in kelvin, over
the steps after the heat-up. This is the signal the operator watches, and kelvin is the unit the
operator reads it in.

### Arguments
- `forecast::AbstractMatrix{<:Real}`: the scaled forecast, 3 rows × 1200 columns.
- `data::NamedTuple`: the batches.
- `i::Int`: the batch number.

### Returns
The error (K).
"""
function temperature_error(forecast::AbstractMatrix{<:Real}, data::NamedTuple, i::Int)::Float64

    # the forecast reactor temperature, in kelvin -
    width = data.upper[REACTOR_TEMPERATURE] - data.lower[REACTOR_TEMPERATURE]; # the range of the signal
    forecast_temperature = data.lower[REACTOR_TEMPERATURE] .+ forecast[REACTOR_TEMPERATURE, :] .* width;

    # the true temperature, in kelvin, at steps 1 to 1200 -
    true_temperature = data.signals[i][2:end, REACTOR_TEMPERATURE];

    # the root mean squared difference over the minutes after the heat-up -
    squared = (forecast_temperature[(WARMUP_STEPS + 1):end] .- true_temperature[(WARMUP_STEPS + 1):end]) .^ 2;
    return sqrt(mean(squared));
end

"""
    peak_deviation_error(forecast::AbstractMatrix{<:Real}, data::NamedTuple, i::Int) -> Float64

The error of the forecast peak temperature deviation of batch `i`, in kelvin: the forecast peak
minus the true peak. A positive error means the forecast calls the batch worse than it was.

### Arguments
- `forecast::AbstractMatrix{<:Real}`: the scaled forecast, 3 rows × 1200 columns.
- `data::NamedTuple`: the batches.
- `i::Int`: the batch number.

### Returns
The error (K).
"""
function peak_deviation_error(forecast::AbstractMatrix{<:Real}, data::NamedTuple, i::Int)::Float64

    # the forecast reactor temperature, in kelvin -
    width = data.upper[REACTOR_TEMPERATURE] - data.lower[REACTOR_TEMPERATURE]; # the range of the signal
    forecast_temperature = data.lower[REACTOR_TEMPERATURE] .+ forecast[REACTOR_TEMPERATURE, :] .* width;

    # the temperature the operator asked for, in minutes 1 to 200 -
    asked_for = data.setpoints[i][2:end];

    # the two peaks -
    forecast_peak = peak_deviation(forecast_temperature, asked_for);
    true_peak = peak_deviation(data.signals[i][2:end, REACTOR_TEMPERATURE], asked_for);

    # return -
    return forecast_peak - true_peak;
end

"""
    score(forecasts::Vector{<:AbstractMatrix}, data::NamedTuple) -> NamedTuple

The score of an emulator on the 12 test batches: the mean whole-run error over the three signals,
the mean error of the reactor temperature in kelvin, and the mean size of the error in the peak
temperature deviation.

### Arguments
- `forecasts::Vector{<:AbstractMatrix}`: one scaled forecast per test batch, in the order of `data.test`.
- `data::NamedTuple`: the batches.

### Returns
The named tuple `(whole_run_error, temperature_error, peak_deviation_error)`. The function throws
an `ArgumentError` when the number of forecasts differs from the number of test batches.
"""
function score(forecasts::Vector{<:AbstractMatrix}, data::NamedTuple)::NamedTuple

    # one forecast per test batch, in the order of data.test -
    if length(forecasts) != length(data.test)
        throw(ArgumentError("the score needs one forecast per test batch, in the order of data.test: $(length(data.test)) forecasts, not $(length(forecasts))"));
    end

    # the three errors of each test batch -
    errors = Float64[];
    temperature_errors = Float64[];
    peak_errors = Float64[];
    for (position, i) ∈ enumerate(data.test) # each test batch
        push!(errors, whole_run_error(forecasts[position], data, i));
        push!(temperature_errors, temperature_error(forecasts[position], data, i));
        push!(peak_errors, abs(peak_deviation_error(forecasts[position], data, i)));
    end

    # the means over the test batches -
    return (whole_run_error = mean(errors), temperature_error = mean(temperature_errors),
        peak_deviation_error = mean(peak_errors));
end

end # module
