# instructor/validation/week-12/runtests.jl
#
# Runs every week 12 notebook that can run from top to bottom and tests the results. The two
# student lab notebooks stop at their TODO cells, so the suite runs each solution notebook in full
# and tests the structure of both notebooks of each lab.
#   julia --startup-file=no --project=. instructor/validation/week-12/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for checkin_case
using Test
using JLD2, Statistics

const WEEK12 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-12"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables -
const L12A_LECTURE = run_notebook_timed(joinpath(WEEK12, "L12a", "CHEME-5820-L12a-Lecture-RecurrentNeuralNetworks-Spring-2027.ipynb"))
const L12A_EXAMPLE = run_notebook_timed(joinpath(WEEK12, "L12a", "CHEME-5820-L12a-Example-RNNTimeSeries-Spring-2027.ipynb"))
const L12A_DERIVATION = run_notebook_timed(joinpath(WEEK12, "L12a", "CHEME-5820-L12a-Derivation-BackpropagationThroughTime-Spring-2027.ipynb"))
const L12A_ADVANCED = run_notebook_timed(joinpath(WEEK12, "L12a", "CHEME-5820-L12a-Advanced-CoagulationSimulation-Spring-2027.ipynb"))
const L12B_STUDENT_PATH = joinpath(WEEK12, "L12b", "CHEME-5820-L12b-Lab-ThrombinRNN-Spring-2027.ipynb")
const L12B_PATH = joinpath(WEEK12, "L12b", "CHEME-5820-L12b-Lab-ThrombinRNNSolution-Spring-2027.ipynb")
const L12B = run_notebook_timed(L12B_PATH; substitutions = CHECKIN)
const L12C_LECTURE = run_notebook_timed(joinpath(WEEK12, "L12c", "CHEME-5820-L12c-Lecture-LSTM-Spring-2027.ipynb"))
const L12C_EXAMPLE = run_notebook_timed(joinpath(WEEK12, "L12c", "CHEME-5820-L12c-Example-LSTMBioreactor-Spring-2027.ipynb"))
const L12C_ADVANCED = run_notebook_timed(joinpath(WEEK12, "L12c", "CHEME-5820-L12c-Advanced-BioreactorSimulation-Spring-2027.ipynb"))
const L12D_STUDENT_PATH = joinpath(WEEK12, "L12d", "CHEME-5820-L12d-Lab-LSTMBioreactor-Spring-2027.ipynb")
const L12D_PATH = joinpath(WEEK12, "L12d", "CHEME-5820-L12d-Lab-LSTMBioreactorSolution-Spring-2027.ipynb")
const L12D = run_notebook_timed(L12D_PATH; substitutions = CHECKIN)

@testset "L12a example trains the Elman RNN" begin
    @test L12A_EXAMPLE.loss_history[end] < L12A_EXAMPLE.loss_history[1]
end

@testset "L12b lab loads the saved Elman RNN and beats holding the last observed value" begin
    path = joinpath(WEEK12, "L12b", "data", "elman_best_model.jld2")
    state = JLD2.load(path, "model_state")
    @test L12B.model.U == state.U
    @test L12B.model.W == state.W
    @test L12B.model.V == state.V
    @test L12B.loss_history == JLD2.load(path, "loss_history")

    # the rollout error of the model on the test curves, against holding the last observed value. The
    # rollout observes only the first value of each curve, so the baseline holds that value -
    T = size(L12B.X_norm, 1)
    model_error = 0.0
    hold_error = 0.0
    for idx ∈ L12B.test_idx
        actual = L12B.X_norm[:, idx]
        predicted = L12B.predict_sequence(L12B.model, actual[1], L12B.fviii_norm[idx], T)
        model_error += mean((predicted .- actual) .^ 2)
        hold_error += mean((actual .- actual[1]) .^ 2)
    end
    @test model_error < hold_error

    # the table of the test curves has the peak errors the activities ask for -
    @test size(L12B.tga_table, 1) == length(L12B.test_idx)
    @test hasproperty(L12B.tga_table, :Peak_Error_pct)
    @test hasproperty(L12B.tga_table, :tpeak_Error_pct)
end

"""
    checkin_with_changed_model(meeting::String, file::String, key::Symbol) -> Float64

The check-in number for the session code `4821` from a copy of the meeting's `src/CheckIn.jl`, next to
a copy of its saved model `data/<file>` whose weight matrix `key` is changed, as the training cell
changes the file when a student trains a new model.
"""
function checkin_with_changed_model(meeting::String, file::String, key::Symbol)::Float64
    folder = mktempdir()
    mkpath(joinpath(folder, "src"))
    mkpath(joinpath(folder, "data"))
    cp(joinpath(WEEK12, meeting, "src", "CheckIn.jl"), joinpath(folder, "src", "CheckIn.jl"))
    saved = JLD2.load(joinpath(WEEK12, meeting, "data", file))
    state = saved["model_state"]
    saved["model_state"] = merge(state, NamedTuple{(key,)}((getfield(state, key) .+ 1,)))
    JLD2.save(joinpath(folder, "data", file), saved)
    workspace = Module()
    Base.include(workspace, joinpath(folder, "src", "CheckIn.jl"))
    # This function was compiled before the file defined the module, so look up both names with invokelatest -
    checkin_module = Base.invokelatest(getfield, workspace, Symbol(meeting * "CheckIn"))
    checkin_number = Base.invokelatest(getfield, checkin_module, :checkin_number)
    return Base.invokelatest(checkin_number, 4821)
end

@testset "L12b check-in number" begin
    # the peak of the lab's simulated thrombin curve at the picked FVIII level, in nM -
    j = checkin_case(4821, 50)
    @test L12B.checkin_number(4821) == round(maximum(L12B.thrombin_matrix[:, j]); digits = 2)
    # a student who trains a new Elman RNN overwrites the saved model, and prints the same number -
    @test checkin_with_changed_model("L12b", "elman_best_model.jld2", :U) == L12B.checkin_number(4821)
    @test_throws ArgumentError L12B.checkin_number(0)
end

@testset "L12c example loads the saved LSTM" begin
    state = JLD2.load(joinpath(WEEK12, "L12c", "data", "lstm_best_model.jld2"), "model_state")
    @test L12C_EXAMPLE.model.Wf == state.Wf
    @test L12C_EXAMPLE.model.Vy == state.Vy
end

@testset "L12d lab loads the saved LSTM and beats holding the last observed value" begin
    path = joinpath(WEEK12, "L12d", "data", "lstm_best_model.jld2")
    state = JLD2.load(path, "model_state")
    @test L12D.model.Wf == state.Wf
    @test L12D.model.Vy == state.Vy
    @test L12D.loss_history == JLD2.load(path, "loss_history")

    # the rollout error of the model on the test runs, against holding the last observed state. The
    # rollout observes only the first state of each run, so the baseline holds that state -
    T = size(L12D.X_norm_arrays[1], 1)
    model_error = 0.0
    hold_error = 0.0
    for idx ∈ L12D.test_idx
        actual = L12D.X_norm_arrays[idx]
        predicted = L12D.predict_sequence(L12D.model, actual[1, :], L12D.cond_norm[idx], T)
        model_error += mean((predicted .- actual) .^ 2)
        hold_error += mean((actual .- actual[1:1, :]) .^ 2)
    end
    @test model_error < hold_error

    # the table of the test runs has the final-titer error the activities ask for -
    @test size(L12D.evaluation_table, 1) == length(L12D.test_idx)
    @test hasproperty(L12D.evaluation_table, :Titer_Error_pct)
end

@testset "L12d check-in number" begin
    # the maximum feed rate of the lab's picked feed policy, in mL/h, as the lab's tables show it -
    j = checkin_case(4821, 50)
    @test L12D.checkin_number(4821) == round(L12D.conditions[j][1] * 1000; digits = 1)
    # a student who trains a new LSTM overwrites the saved model, and prints the same number -
    @test checkin_with_changed_model("L12d", "lstm_best_model.jld2", :Wf) == L12D.checkin_number(4821)
    @test_throws ArgumentError L12D.checkin_number(0)
end

@testset "week 12 lab structure" begin
    for path ∈ (L12B_STUDENT_PATH, L12B_PATH, L12D_STUDENT_PATH, L12D_PATH)
        s = lab_structure(path)
        @test s.activities == 3
        @test s.last_code_cell == CHECKIN_CELL
        @test s.outputs == 0
    end
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK12))
end
