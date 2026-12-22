# Run from the repository root with julia --startup-file=no --project=. instructor/models/train_l14d.jl
const LAB = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-14", "L14d"))
include(joinpath(LAB, "src", "Compute-solution.jl"))
include(joinpath(LAB, "Include.jl"))

# Keep the last 100 trajectories out of both fits -
data = ReactorWindows.experiment(500; seed = 1404)
training = learning_data(data, 1:400)
model = ReactorJEPA.build_model(Xoshiro(1404))
history = fit_jepa!(model, training)

# Decode physical quantities only after freezing the joint embedding -
Z = forecast_states(model, training)
Y = stack(ReactorJEPA.targets.(data.runs[1:400]))
fit_readout!(model, Z, Y)

# Save the weights and loss history for offline use -
path = joinpath(LAB, "data", "reactor-jepa.jld2")
JLD2.jldsave(path; weights = Flux.state(model), history)
println("Saved ", path, " with final training loss ", last(history))
