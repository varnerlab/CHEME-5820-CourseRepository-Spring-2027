# instructor/models/build_l13d.jl
#
# Builds the data and the reference checkpoints of the L13d lab:
#   julia --startup-file=no --project=. instructor/models/build_l13d.jl runs   (the run file only)
#   julia --startup-file=no --project=. instructor/models/build_l13d.jl all    (the runs and every model)
# The files go to weeks/week-13/L13d/data/.
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
const L13D = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13d"))
include(joinpath(L13D, "src", "Runs.jl"))
include(joinpath(L13D, "src", "Emulators.jl"))
using .L13dRuns, .L13dEmulators

mode = "all"
if length(ARGS) >= 1
    mode = ARGS[1]
end

# the runs -
data = build_runs()
save_runs(joinpath(L13D, "data", "l13d_runs.jld2"), data)
println("RUNS-SAVED")
