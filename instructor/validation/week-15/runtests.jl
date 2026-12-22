# instructor/validation/week-15/runtests.jl
#
# Runs every week 15 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-15/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for checkin_case
using Test
using JLD2, DataFrames
import JSON
import Printf

const WEEK15 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-15"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables. The student lab leaves
# its main code blocks commented out, so the suite runs the solution and checks the structure of both -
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

@testset "no familiar entry uses the words of the L15c lecture's new entry" begin
    entries = L15C_EXAMPLE.entries
    familiar = entries.entry[entries.wording .== "familiar"]
    @test length(familiar) == 456 && nrow(entries) == 600
    @test !any(occursin("sugar", lowercase(entry)) for entry ∈ familiar)
    @test isempty(intersect(familiar, entries.entry[entries.wording .== "new"]))
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK15))
end
