# instructor/validation/test_week_13_models.jl
#
# Tests the models of the week 13 meetings L13c and L13d without their notebooks: the L13d
# reactor batches, the four L13d emulators and their checkpoints, and the deep S4 language model
# of the L13c example.
#   julia --startup-file=no --project=. instructor/validation/test_week_13_models.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Test, Random, Statistics, Flux, JLD2, TOML

const L13D = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13d"))
include(joinpath(L13D, "src", "Runs.jl"))
include(joinpath(L13D, "src", "Emulators.jl"))
using .L13dRuns, .L13dEmulators
const DATA = load_runs(joinpath(L13D, "data", "l13d_runs.jld2"))

@testset "the L13d batch file equals a fresh simulation" begin
    fresh = build_runs()
    @test fresh.train == DATA.train && fresh.test == DATA.test
    @test length(DATA.train) == 48 && length(DATA.test) == 12 && sort(vcat(DATA.train, DATA.test)) == 1:60
    @test fresh.conditions == DATA.conditions
    @test size(DATA.signals[1]) == (RUN_STEPS + 1, NUMBER_OF_SIGNALS) # every step of every temperature
    @test size(controls(DATA, 1)) == (NUMBER_OF_INPUTS, RUN_STEPS)
    # Rounding in the simulator differs a little between Julia versions: about 4e-8 from 1.12 to 1.14 -
    @test maximum(maximum(abs.(fresh.measurements[i] .- DATA.measurements[i])) for i ∈ 1:NUMBER_OF_RUNS) <= 1e-6
end

@testset "the batches spread over the tolerance the reactor must hold" begin
    peaks = [peak_deviation(DATA.signals[i][2:end, REACTOR_TEMPERATURE], DATA.setpoints[i][2:end]) for i ∈ 1:NUMBER_OF_RUNS]
    @test count(<=(ChyllaHaaseReactor.tolerance()), peaks) >= 20 # some batches hold the tolerance
    @test count(>(ChyllaHaaseReactor.tolerance()), peaks) >= 20 # and some break it
end

@testset "the fixed LegS memory with a linear output reproduces the 2026-12-22 run" begin
    model = fit_fixed_linear(DATA)
    result = score([forecast(model, DATA, i) for i ∈ DATA.test], DATA)
    @test abs(result.whole_run_error - 0.0496) <= 0.002
    @test abs(result.temperature_error - 0.29) <= 0.03
end

# load the three trained checkpoints, fit the baseline, and score all four on the test runs -
function load_scores()
    fixed = fit_fixed_linear(DATA)
    models = Dict(
        "fixed_linear" => fixed,
        "fixed_nonlinear" => load_model!(build_fixed_nonlinear(fixed; rng = Xoshiro(1)), joinpath(L13D, "data", "l13d_fixed_nonlinear.jld2")),
        "learned_linear" => load_model!(build_learned_linear(DATA; rng = Xoshiro(1)), joinpath(L13D, "data", "l13d_learned_linear.jld2")),
        "deep_s4" => load_model!(build_deep(; rng = Xoshiro(1)), joinpath(L13D, "data", "l13d_deep_s4.jld2")))
    scores = Dict(name => score([forecast(model, DATA, i) for i ∈ DATA.test], DATA) for (name, model) ∈ models)
    return models, scores
end

@testset "the four L13d emulators separate on the memory, not on the readout" begin
    (models, s) = load_scores()
    # Learning where the memory sits is what pays off on this plant -
    @test s["learned_linear"].whole_run_error <= 0.040
    @test s["deep_s4"].whole_run_error <= 0.025
    @test s["deep_s4"].whole_run_error < s["learned_linear"].whole_run_error < s["fixed_linear"].whole_run_error
    # A nonlinear readout on fixed memory does not improve the whole-run error -
    @test s["fixed_nonlinear"].whole_run_error >= s["fixed_linear"].whole_run_error - 0.005
    # It does forecast the peak deviation better than any other emulator -
    @test s["fixed_nonlinear"].peak_deviation_error < s["fixed_linear"].peak_deviation_error
    for name ∈ ("fixed_nonlinear", "learned_linear", "deep_s4")
        @test eltype(forecast(models[name], DATA, DATA.test[1])) == Float32
    end
end

@testset "the score refuses forecasts that are not one per test batch" begin
    model = fit_fixed_linear(DATA)
    @test_throws ArgumentError score([forecast(model, DATA, i) for i ∈ 1:NUMBER_OF_RUNS], DATA)
    @test_throws ArgumentError score([forecast(model, DATA, i) for i ∈ DATA.test[1:(end - 1)]], DATA)
end

@testset "the parameter counts are the parameters that training changes" begin
    model = build_learned_linear(DATA; rng = Xoshiro(1))
    @test parameter_count(model) == 4 * 4 * 5 + 5 + 3 * 40 + 3 * 5 + 3 # a, ω, Br, Bi, logΔ, W, D, b: 223
    report = TOML.parsefile(joinpath(@__DIR__, "..", "models", "l13d-report.toml"))
    @test report["learned_linear"]["parameters"] == 223
end

@testset "each L13d model trains within the budget" begin
    report = TOML.parsefile(joinpath(@__DIR__, "..", "models", "l13d-report.toml"))
    seconds = [report[name]["seconds"] for name ∈ ("fixed_nonlinear", "learned_linear", "deep_s4")]
    @test all(seconds .<= 300) # the lab's rule: no model takes more than five minutes
    @test sum(seconds) <= 900 # and the whole lab trains in under fifteen minutes
end

const L13C = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13c"))
const L13B = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13b"))
include(joinpath(L13C, "src", "S4LanguageModel.jl"))
using .L13cS4LanguageModel
include(joinpath(L13B, "src", "Shakespeare.jl")) # build_vocab and encode

@testset "the L13c S4 language model matches NanoGPT's size and reads Shakespeare" begin
    text = read(joinpath(L13B, "data", "input.txt"), String)
    vocab = build_vocab(text)
    ids = encode(text, vocab)
    validation_ids = ids[(round(Int, 0.9 * length(ids)) + 1):end] # the L13b lab's split
    model = S4LanguageModel(vocab.vocab_size, 64, 32, 4, 128; rng = Xoshiro(42))
    @test abs(n_parameters(model) - 215_552) <= 0.05 * 215_552
    saved = JLD2.load(joinpath(L13C, "data", "s4lm_d64_m32_l4_c128.jld2"))
    Flux.loadmodel!(model, saved["model_state"])
    loss = validation_loss(s4lm_loss, model, validation_ids, 128)
    @test isfinite(loss) && loss < 2.0 # a uniform guess scores log(65) ≈ 4.17
    sample_ids = generate(model, encode("ROMEO:", vocab), 50; temperature = 0.8, rng = Xoshiro(7))
    @test length(sample_ids) == 56 && all(1 .<= sample_ids .<= vocab.vocab_size)
    @test sample_ids == generate(model, encode("ROMEO:", vocab), 50; temperature = 0.8, rng = Xoshiro(7))
    report = TOML.parsefile(joinpath(@__DIR__, "..", "models", "l13c-report.toml"))
    @test report["s4"]["validation_loss"] ≈ loss atol = 1e-4
    @test haskey(report["nanogpt"], "validation_loss") && report["nanogpt"]["parameters"] == 215_552
end
