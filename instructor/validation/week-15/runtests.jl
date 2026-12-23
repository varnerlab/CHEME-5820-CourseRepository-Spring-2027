# instructor/validation/week-15/runtests.jl
#
# Run lectures, examples and lab solutions, then check the student handouts.
#   julia --startup-file=no --project=. instructor/validation/week-15/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for checkin_case
using Test
using JLD2, DataFrames
import JSON
import Printf

const WEEK15 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-15"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables. Check the student
# handouts separately because they contain unfinished work -
const L15A_LECTURE_PATH = joinpath(WEEK15, "L15a", "CHEME-5820-L15a-Lecture-GraphNeuralNetworks-Spring-2027.ipynb")
const L15A_LECTURE = run_notebook_timed(L15A_LECTURE_PATH)
const L15A_EXAMPLE = run_notebook_timed(joinpath(WEEK15, "L15a", "CHEME-5820-L15a-Example-GraphNeuralNetworks-Spring-2027.ipynb"))
const L15B_STUDENT_PATH = joinpath(WEEK15, "L15b", "CHEME-5820-L15b-Lab-MUTAGGraphNetwork-Spring-2027.ipynb")
const L15B_PATH = joinpath(WEEK15, "L15b", "CHEME-5820-L15b-Lab-MUTAGGraphNetworkSolution-Spring-2027.ipynb")
const L15B = run_notebook_timed(L15B_PATH; substitutions = CHECKIN)
const L15C_LECTURE_PATH = joinpath(WEEK15, "L15c", "CHEME-5820-L15c-Lecture-DecisionModels-Spring-2027.ipynb")
const L15C_EXAMPLE = run_notebook_timed(joinpath(WEEK15, "L15c", "CHEME-5820-L15c-Example-ShiftLogDecisions-Spring-2027.ipynb"))

@testset "L15a lecture has three objectives, three takeaways, and the CHEME 5800 graphs link" begin
    cells = JSON.parsefile(L15A_LECTURE_PATH)["cells"]
    markdown = [join(c["source"]) for c ∈ cells if c["cell_type"] == "markdown"]
    objectives = only(filter(s -> occursin("__Learning Objectives:__", s), markdown))
    takeaways = only(filter(s -> occursin("__Key Takeaways:__", s), markdown))
    @test count(l -> startswith(l, "> * "), split(objectives, "\n")) == 3
    @test count(l -> startswith(l, "> * "), split(takeaways, "\n")) == 3
    @test any(s -> occursin("CHEME-5800-CourseRepository-Fall-2026/tree/main/weeks/week-04", s), markdown)
end

@testset "L15a example: the propagation matrix and oversmoothing" begin
    P = L15A_EXAMPLE.P
    @test maximum(abs.(P .- P')) < 1e-12
    @test isapprox(maximum(L15A_EXAMPLE.eigs_P), 1.0; atol = 1e-10)
    sweep = L15A_EXAMPLE.sweep_L
    @test sweep.cos_sim_mean[end] > sweep.cos_sim_mean[1] # deeper stacks pull the embeddings together
end

@testset "the MUTAG file gives the 188 MUTAG graphs" begin
    graphs = L15B.graphs
    @test length(graphs) == 188
    @test sum(g.num_nodes for g ∈ graphs) == 3371
    @test sum(g.num_edges for g ∈ graphs) == 7442
    labels = JLD2.load(joinpath(WEEK15, "L15b", "data", "mutag.jld2"), "graph_labels")
    @test count(==(1), labels) == 125 && count(==(-1), labels) == 63
    @test all(size(g.ndata.x, 1) == 7 for g ∈ graphs) # the one-hot atom types
    @test length(L15B.training_graphs) == 150 && length(L15B.testing_graphs) == 38
end

@testset "L15b solution classifies the test molecules better than the majority class" begin
    majority = maximum(vec(sum(L15B.ytest; dims = 2))) / size(L15B.ytest, 2)
    test = L15B.eval_loss_accuracy(L15B.mymodel, L15B.test_loader, L15B.Flux.cpu)
    @test test.acc > 100 * majority
end

@testset "L15b pooling table compares mean and max pooling" begin
    table = L15B.pooling_table
    @test table.pooling == ["mean", "max"]
    @test all(0 .<= table.test_acc .<= 100)
end

@testset "L15b sweep table labels each configuration once" begin
    @test allunique(L15B.sweep_results.label)
    @test nrow(L15B.sweep_results) == length(L15B.sweep_configs)
end

"""
    most_common_share(checkin_number::Function) -> Float64

The share of the session codes `1000` to `9999` that give the most common check-in number. A student
who types that number without running the lab matches this share of the sessions.
"""
function most_common_share(checkin_number::Function)::Float64
    counts = Dict{Float64, Int}()
    for code ∈ 1000:9999
        number = checkin_number(code)
        counts[number] = get(counts, number, 0) + 1
    end
    return maximum(values(counts)) / 9000
end

@testset "L15b check-in number" begin
    k = checkin_case(4821, 188)
    @test L15B.checkin_number(4821) == sum(g.num_edges for g ∈ L15B.graphs[1:k])
    @test most_common_share(L15B.checkin_number) < 0.03 # the number is hard to guess
    @test_throws ArgumentError L15B.checkin_number(0)
end

@testset "week 15 lab structure" begin
    for path ∈ (L15B_STUDENT_PATH, L15B_PATH)
        s = lab_structure(path)
        @test s.activities == 3
        @test s.last_code_cell == CHECKIN_CELL
        @test s.outputs == 0
    end
end

@testset "L15c lecture has three objectives, three takeaways, and its sections in order" begin
    cells = JSON.parsefile(L15C_LECTURE_PATH)["cells"]
    markdown = [join(c["source"]) for c ∈ cells if c["cell_type"] == "markdown"]
    objectives = only(filter(s -> occursin("__Learning Objectives:__", s), markdown))
    takeaways = only(filter(s -> occursin("__Key Takeaways:__", s), markdown))
    @test count(l -> startswith(l, "> * "), split(objectives, "\n")) == 3
    @test count(l -> startswith(l, "> * "), split(takeaways, "\n")) == 3
    headings = [first(split(s, "\n")) for s ∈ markdown]
    sections = ["## Example", "## Typed Questions", "## A Decision Model", "## Train for Honest Probabilities",
        "## What Does the Reader Bring?", "## When Can We Trust the Probabilities?", "## Fast Decisions and Slow Decisions", "## Summary"]
    positions = [findfirst(==(section), headings) for section ∈ sections]
    @test all(!isnothing, positions)
    @test issorted(positions)
end

@testset "the tables of the L15c lecture come from the L15c example" begin
    lecture = join([join(c["source"]) for c ∈ JSON.parsefile(L15C_LECTURE_PATH)["cells"]], "\n")
    results = L15C_EXAMPLE.results # rows 1 to 3 are NanoGPT, and rows 4 to 6 are the pretrained reader
    questions = ["Noul: above normal?", "Choice: which of six topics?", "Score: which of four levels?"]
    names = ["Noul", "Choice", "Score"]
    calibration = L15C_EXAMPLE.calibration
    for q ∈ 1:3
        values = [results.accuracy_familiar[q], results.accuracy_new[q], results.accuracy_familiar[q + 3], results.accuracy_new[q + 3]]
        cells = join(["$(round(Int, 100 * v))%" for v ∈ values], " | ")
        @test occursin("| $(questions[q]) | $(cells) |", lecture)
        losses = [calibration.loss_uncalibrated[q], calibration.loss_β_familiar[q], calibration.loss_β_new[q]]
        cells = join([Printf.@sprintf("%.2f", v) for v ∈ losses], " | ")
        @test occursin("| $(names[q]) | $(cells) |", lecture)
    end
    @test length(L15C_EXAMPLE.sets.train) == 336 # the number of labeled entries in the lecture
    @test JLD2.load(joinpath(WEEK15, "L15c", "data", "log-vectors.jld2"), "nanogpt_parameters") == 120_064
end

@testset "L15c inverse temperature search with a certain and correct head" begin

    # One head with two options, whose scores differ by 30 on every entry. A larger inverse temperature
    # always lowers the loss, although the probability of the true option rounds to one -
    head = L15C_EXAMPLE.Flux.Dense(Float32[15 0; -15 0], false)
    model = L15C_EXAMPLE.MyDecisionHeads([head])
    X = Float32[1 -1 1; 0 0 0]
    @test L15C_EXAMPLE.fit_inverse_temperature(model, X, [1, 2, 1], 1) ≈ 20.0

    # The loss from the scores matches the loss from the probabilities when nothing rounds -
    scores = [0.3 -1.2; 0.1 0.4; -0.5 0.9]
    P = L15C_EXAMPLE.softmax(1.7 .* scores; dims = 1)
    @test L15C_EXAMPLE.log_loss_from_scores(scores, [1, 3], 1.7) ≈ L15C_EXAMPLE.score_answers(P, [1, 3]).log_loss

    # The three pretrained heads get every familiar calibration entry right -
    @test all(L15C_EXAMPLE.calibration.β_familiar .≈ 20.0)
end

@testset "L15c reactor notes and the held-out example in the diagram" begin

    # Each topic has 19 familiar and six new expressions per level -
    entries = L15C_EXAMPLE.entries
    familiar = entries.entry[entries.wording .== "familiar"]
    @test length(familiar) == 456 && nrow(entries) == 600
    @test allunique(entries.entry)
    @test unique(entries.topic) == ["reactor temperature", "feed rate", "valve position",
        "viscosity", "reaction heat", "wall fouling"]
    for group ∈ groupby(entries, [:topic, :level])

        # Check both wording groups before testing the reader -
        @test count(==("familiar"), group.wording) == 19
        @test count(==("new"), group.wording) == 6
    end

    # Reproduce the red bars in the figure with the pretrained reader -
    @test !any(occursin("dosing", lowercase(entry)) for entry ∈ familiar)
    i = only(findall(==("The flow through the dosing line is through the roof."), entries.entry))
    @test i ∈ L15C_EXAMPLE.sets.new
    @test L15C_EXAMPLE.answers[:, i] == [1, 2, 4]
    model = L15C_EXAMPLE.models["pretrained"]
    x = L15C_EXAMPLE.inputs["pretrained"][:, i:i]
    for (q, expected) ∈ enumerate((0.99, 0.79, 0.96))

        # Read the probability of the correct option in the displayed order -
        p = vec(L15C_EXAMPLE.answer(model, x, q))
        @test argmax(p) == L15C_EXAMPLE.answers[q, i]
        @test round(maximum(p); digits = 2) == expected
    end
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK15))
end

# Check the L15d handout and run the solution in a fresh module -
const L15D_STUDENT = joinpath(WEEK15, "L15d", "CHEME-5820-L15d-Lab-BatchDecisions-Spring-2027.ipynb")
const L15D_SOLUTION = joinpath(WEEK15, "L15d", "CHEME-5820-L15d-Lab-BatchDecisionsSolution-Spring-2027.ipynb")
const L15D = run_notebook_timed(L15D_SOLUTION; substitutions = CHECKIN)

const L15D_STUBS = Module(:Student)
Base.include(L15D_STUBS, joinpath(WEEK15, "L15d", "src", "Compute.jl"))

@testset "L15d notebooks and check-in" begin

    # Both notebooks carry the three activities and finish with the standard cell -
    for path ∈ (L15D_STUDENT, L15D_SOLUTION)

        # Check the distributed file before any cell runs -
        structure = lab_structure(path)
        @test structure.activities == 3
        @test structure.last_code_cell == CHECKIN_CELL
        @test structure.outputs == 0
    end

    # Each unfinished function must stop at its own TODO -
    student = L15D_STUBS
    @test_throws ArgumentError L15D.checkin_number(0)
    @test_throws ErrorException student.L15dDecisions.peak_band(0.1)
    @test_throws ErrorException student.L15dDecisions.labels(0.6, false)
    @test_throws ErrorException student.L15dDecisions.calibration_error(ones(1, 1), [1])
    @test isfinite(L15D.checkin_number(10^3))
end

@testset "L15d operating labels and calibration under fouling" begin

    # Verify the shared checkpoint and separate the runs by cleaning history -
    reference = joinpath(WEEK15, "..", "week-14", "L14d", "data", "reactor-jepa.jld2")
    @test read(reference) == read(joinpath(WEEK15, "L15d", "data", "reactor-jepa.jld2"))
    sets = L15D.sets
    @test sort(vcat(sets...)) == collect(1:1000)
    @test all(L15D.data.batch[vcat(sets.train, sets.early)] .<= 3)
    @test all(L15D.data.batch[sets.calibration] .== 4)
    @test all(L15D.data.batch[sets.test] .== 5)

    # Check the Noul against the sampled record and the bands at every cutoff -
    rules = L15D.L15dDecisions
    @test (L15D.answers[1, :] .== 1) == (L15D.observations.peak .<= 0.6)
    @test rules.peak_band.(nextfloat.([0.3, 0.6, 1.2])) == [2, 3, 4]
    @test Set(L15D.answers[2, sets.train]) == Set(1:3)
    @test Set(L15D.answers[3, sets.test]) == Set(1:4)

    # Two predictions in the same bin can cancel their signed errors -
    @test rules.calibration_error([0.75 0.75; 0.25 0.25], [1, 2]; bins = 4) ≈ 0.25
    @test rules.calibration_error([0.75 0.8; 0.25 0.2], [1, 2]; bins = 4) ≈ 0.525

    # Check the reported shift and the two directions of the calibration effect -
    table = L15D.results
    @test table.accuracy[7:8] ≈ [0.75, 0.595]
    @test all(table.log_loss[3:3:6] .< table.log_loss[2:3:5])
    @test table.log_loss[9] > table.log_loss[8]
    @test table.ECE[9] > table.ECE[8]
end
