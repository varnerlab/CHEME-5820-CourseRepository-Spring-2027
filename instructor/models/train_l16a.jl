# instructor/models/train_l16a.jl
#
# Trains the JEPA of the L14c example with that example's settings, and saves it for the L16a example:
#   julia --startup-file=no --project=. instructor/models/train_l16a.jl
# The run takes a few seconds. The file goes to weeks/week-16/L16a/data/tank-world-model.jld2.
include(joinpath(@__DIR__, "..", "..", "weeks", "week-14", "L14c", "Include.jl"))
using JLD2

const TARGET = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-16", "L16a", "data", "tank-world-model.jld2"))

rng = Xoshiro(5820) # the seed of the L14c example
sensors = build_sensors(rng)
training_runs = simulate_runs(rng, sensors)
model = build_jepa(Xoshiro(5820))
train_model!(jepa_loss, model, training_runs; epochs = 100)
Z = model.encoder(reshape(training_runs.readings, 20, :))
readout = fit_readout(Z, reshape(training_runs.states, 2, :))
JLD2.save(TARGET, "model_state", Flux.state(model), "readout", readout, "liquid_weights", sensors.liquid_weights,
    "gains", sensors.gains, "interference_weights", sensors.interference_weights)
println("wrote ", TARGET)
