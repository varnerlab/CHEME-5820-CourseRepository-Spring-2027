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
using Random, LinearAlgebra, TOML, Printf

mode = "all"
if length(ARGS) >= 1
    mode = ARGS[1]
end

# the runs -
data = build_runs()
save_runs(joinpath(L13D, "data", "l13d_runs.jld2"), data)
println("RUNS-SAVED")

if mode == "all"
    LinearAlgebra.BLAS.set_num_threads(4) # the budget is measured with four BLAS threads and one Julia thread

    # the settings of each trained model: (iterations, learning rate) -
    settings = Dict("fixed_nonlinear" => (1500, 1e-3), "learned_linear" => (1500, 2e-3), "deep_s4" => (1000, 2e-3))
    if length(ARGS) >= 2 # a short trial: the same models with fewer iterations, saving nothing
        settings = Dict(name => (parse(Int, ARGS[2]), value[2]) for (name, value) ∈ settings)
    end
    trial = length(ARGS) >= 2

    # the baseline: the fixed LegS memory with a linear output, fit by ridge regression -
    fixed = fit_fixed_linear(data)
    baseline = score([forecast(fixed, data, i) for i ∈ data.test], data)
    report = Dict{String, Any}("fixed_linear" => Dict("seconds" => 0.0, "iterations" => 0, "parameters" => length(fixed.C),
        "whole_run_error" => baseline.whole_run_error, "temperature_error" => baseline.temperature_error,
        "peak_deviation_error" => baseline.peak_deviation_error))
    @printf("%-16s whole-run error %.4f  temperature error %.2f K  peak error %.3f\n", "fixed_linear", baseline.whole_run_error, baseline.temperature_error, baseline.peak_deviation_error)

    # each trained model, in the order of the two-by-two comparison -
    for name ∈ ("fixed_nonlinear", "learned_linear", "deep_s4")
        model = nothing
        if name == "fixed_nonlinear"
            model = build_fixed_nonlinear(fixed; rng = Xoshiro(1))
        elseif name == "learned_linear"
            model = build_learned_linear(data; rng = Xoshiro(1))
        else
            model = build_deep(; rng = Xoshiro(1))
        end
        (iterations, η) = settings[name]
        start = time()
        losses = train!(model, data; iterations = iterations, η = η)
        seconds = time() - start
        result = score([forecast(model, data, i) for i ∈ data.test], data)
        @printf("%-16s %5d iterations in %6.1f s  whole-run error %.4f  temperature error %.2f K  peak error %.3f\n",
            name, iterations, seconds, result.whole_run_error, result.temperature_error, result.peak_deviation_error)
        flush(stdout)
        report[name] = Dict("seconds" => round(seconds; digits = 1), "iterations" => iterations, "learning_rate" => η,
            "parameters" => parameter_count(model), "whole_run_error" => result.whole_run_error,
            "temperature_error" => result.temperature_error, "peak_deviation_error" => result.peak_deviation_error)
        if !trial
            save_model(joinpath(L13D, "data", "l13d_$(name).jld2"), model; seconds = seconds, losses = losses)
        end
    end

    # the report, for the tests and for the L13d notebook -
    if !trial
        report["settings"] = Dict("blas_threads" => 4, "julia_threads" => Threads.nthreads(), "training_seed" => 1)
        io = open(joinpath(@__DIR__, "l13d-report.toml"), "w")
        TOML.print(io, report; sorted = true)
        close(io)
        println("MODELS-SAVED")
    end
end
