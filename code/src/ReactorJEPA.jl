# Reactor version of the heated-tank JEPA. The same frozen model serves the later labs.
module ReactorJEPA

using ..ReactorWindows
using VLDataScienceMachineLearningPackage: MyDeepStateSpaceModel, build
using Random, Statistics
import Flux, JLD2

"""
    build_model(rng)

Build a shared S4 encoder for five signals, an eight-coordinate embedding
predictor and a separate four-output readout. Only the first two train together.
"""
function build_model(rng)

    # Mix the five signals across two layers of diagonal memories -
    encoder = build(MyDeepStateSpaceModel, (inputs = 5, outputs = 8, width = 12,
        modes = 4, layers = 2, Δ_min = 0.01, Δ_max = 1.0, rng = rng, precision = Float32))

    # Advance eight coordinates using five known quantities from the schedule -
    init = Flux.glorot_uniform(rng)
    predictor = Flux.Chain(Flux.Dense(13 => 48, tanh; init), Flux.Dense(48 => 8; init))

    # Read physical quantities from the predicted embedding after training -
    readout = Flux.Chain(Flux.Dense(8 => 64, tanh; init), Flux.Dense(64 => 4; init))
    return (; encoder, predictor, readout)
end

"""
    window(run, stop)

Return a 5 × 40 matrix of scaled signals for the forty minutes just before
minute stop. Average the six ten-second readings in each minute. The fixed
origins and scales are in K, K, K, percent and kg/s, respectively.
"""
function window(run, stop)

    # Average only readings strictly before the boundary of the forecast -
    sensors = ReactorWindows.readings(run, stop - 40, stop)
    X = dropdims(mean(reshape(sensors, 5, 6, 40); dims = 2); dims = 2)

    # Set physical scales without using statistics from future batches -
    origin = [353.16, 340, 340, 50, 0] # polymer B setpoint, coolant references, neutral valve and no feed
    scale = [5, 15, 15, 25, 0.006]
    return Float32.((X .- origin) ./ scale)
end

"""
    controls(feed)

Encode a 200-minute schedule in kg/s as eight columns of predictor inputs.
Rates must be constant within ten-minute blocks. Each column uses the rate
just before the interval, the next two rates, total mass fed through the
end of the interval and elapsed time. No future measurements enter.
"""
function controls(feed)

    # Each block holds the same rate for ten minutes -
    length(feed) == 200 || throw(ArgumentError("Expected 200 minute rates."))
    blocks = reshape(feed, 10, 20)
    all(blocks .== blocks[1:1, :]) || throw(ArgumentError("Hold each rate for ten minutes."))
    U = zeros(Float32, 5, 8)

    # At minute 40 the first four blocks have already run -
    for k ∈ 1:8

        # Include both the change of rate and the total delivered by this point -
        b = 4 + 2k # last block of this prediction
        U[1:3, k] = blocks[1, b-2:b] ./ 0.006 # normalize the three rates in kg/s
        U[4, k] = 600 * sum(blocks[1, 1:b]) / 40 # cumulative mass in units of 40 kg
        U[5, k] = b / 20 # fraction of the batch elapsed
    end
    return U
end

"""
    encode(encoder, X)

Read one 5 × 40 window per batch along dimension three of X. Return eight
coordinates per column, taken from the last time step of the S4 encoder.
"""
function encode(encoder, X)

    # Each final state summarizes the preceding forty minutes -
    return encoder(X)[:, end, :]
end

"""
    roll(model, Z, U)

Advance a matrix of context columns Z under the corresponding controls U
(features × intervals × batches). Return the predicted embeddings only,
with dimensions coordinates × intervals × batches.
"""
function roll(model, Z, U)

    # Keep the time axis separate from the batch axis -
    result = zeros(Float32, size(Z, 1), size(U, 2), size(Z, 2))

    # Feed the prediction back at every step -
    for k ∈ axes(U, 2)

        # The only new input is the scheduled feed and clock -
        Z = model.predictor(vcat(Z, U[:, k, :]))
        result[:, k, :] = Z
    end
    return result
end

"""
    targets(run)

For eight successive 20-minute intervals after minute 40, return the endpoint
reaction heat (kW), conversion (fraction), newly formed polymer (kg since time
zero), and peak absolute temperature deviation (K) in the interval.
"""
function targets(run)

    # Use the simulator's hidden state only as a label for the physical readout -
    Y = zeros(4, 8)
    for k ∈ 1:8

        # Include the right endpoint and exclude the preceding boundary -
        j = 1 + 6 * (40 + 20k) # six samples per minute, starting at row one
        rows = (j - 119):j # 120 readings in twenty minutes
        peak = maximum(abs.(run.T[rows] .- run.setpoint[rows]))
        Y[:, k] = [run.reaction_heat[j], run.conversion[j], run.polymer[j] - run.polymer[1], peak]
    end
    return Y
end

"""
    decode(model, Z)

Read the four rows of physical quantities defined by targets from predicted
embeddings (coordinates × intervals × batches). Undo the scales used for fitting.
"""
function decode(model, Z)

    # Bound fractions and nonnegative physical quantities at their natural limits -
    Y = Float64.(model.readout(reshape(Z, 8, :)))
    Y[1, :] = max.(0, 5 .* Y[1, :]) # kW
    Y[2, :] = clamp.(Y[2, :], 0, 1)
    Y[3, :] = max.(0, 40 .* Y[3, :]) # kg
    Y[4, :] = max.(0, expm1.(Y[4, :])) # undo log(1 + peak in K)
    return reshape(Y, 4, size(Z, 2), size(Z, 3))
end

"""
    load_model(path)

Restore the encoder, predictor and readout weights from the course checkpoint.
"""
function load_model(path)

    # Restore arrays into the same architecture used for training -
    model = build_model(Xoshiro(1))
    Flux.loadmodel!(model, JLD2.load(path, "weights"))
    return model
end

end
