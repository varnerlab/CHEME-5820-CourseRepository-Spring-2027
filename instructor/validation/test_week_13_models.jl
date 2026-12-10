# instructor/validation/test_week_13_models.jl
#
# Tests the models of the week 13 meetings L13c and L13d before their notebooks exist: the L13d
# bioreactor runs, the four L13d emulators and their checkpoints, and the deep S4 language model
# of the L13c example.
#   julia --startup-file=no --project=. instructor/validation/test_week_13_models.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Test, Random, Statistics, Flux, JLD2, TOML

const L13D = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13d"))
include(joinpath(L13D, "src", "Runs.jl"))
include(joinpath(L13D, "src", "Emulators.jl"))
using .L13dRuns, .L13dEmulators
const DATA = load_runs(joinpath(L13D, "data", "l13d_runs.jld2"))

@testset "the L13d run file equals a fresh simulation" begin
    fresh = build_runs()
    @test fresh.train == DATA.train && fresh.test == DATA.test
    @test length(DATA.train) == 40 && length(DATA.test) == 10 && sort(vcat(DATA.train, DATA.test)) == 1:50
    @test fresh.policies == DATA.policies
    @test maximum(maximum(abs.(fresh.measurements[i] .- DATA.measurements[i])) for i ∈ 1:50) <= 1e-12
end

@testset "the fixed LegS memory with a linear output reproduces the 2026-12-09 test" begin
    model = fit_fixed_linear(DATA)
    result = score([forecast(model, DATA, i) for i ∈ DATA.test], DATA)
    @test abs(result.whole_run_error - 0.2265) <= 0.002
    @test abs(result.final_titer_error - 0.592) <= 0.01
end
