# instructor/validation/week-14/runtests.jl
#
# Runs every week 14 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-14/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
using Test
using DataFrames
import JSON

const WEEK14 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-14"))

# Run every notebook at the top level, before the test sets read its variables -
const L14A_LECTURE_PATH = joinpath(WEEK14, "L14a", "CHEME-5820-L14a-Lecture-ContrastiveLearning-Spring-2027.ipynb")
const L14A_EXAMPLE = run_notebook_timed(joinpath(WEEK14, "L14a", "CHEME-5820-L14a-Example-DigitsWithoutLabels-Spring-2027.ipynb"))
const L14C_LECTURE_PATH = joinpath(WEEK14, "L14c", "CHEME-5820-L14c-Lecture-JointEmbeddingPrediction-Spring-2027.ipynb")
const L14C_EXAMPLE = run_notebook_timed(joinpath(WEEK14, "L14c", "CHEME-5820-L14c-Example-HeatedTankJEPA-Spring-2027.ipynb"))

"""
    check_lecture(path::String, sections::Vector{String})

Test that a lecture has three objectives, three takeaways, and its sections in the given order.
"""
function check_lecture(path::String, sections::Vector{String})
    cells = JSON.parsefile(path)["cells"]
    markdown = [join(c["source"]) for c ∈ cells if c["cell_type"] == "markdown"]
    objectives = only(filter(s -> occursin("__Learning Objectives:__", s), markdown))
    takeaways = only(filter(s -> occursin("__Key Takeaways:__", s), markdown))
    @test count(l -> startswith(l, "> * "), split(objectives, "\n")) == 3
    @test count(l -> startswith(l, "> * "), split(takeaways, "\n")) == 3
    headings = [first(split(s, "\n")) for s ∈ markdown]
    positions = [findfirst(==(section), headings) for section ∈ sections]
    @test all(!isnothing, positions)
    @test issorted(positions)
end

"""
    lecture_text(path::String) -> String

Return the text of all the cells of a notebook.
"""
function lecture_text(path::String)::String
    return join([join(c["source"]) for c ∈ JSON.parsefile(path)["cells"]], "\n")
end

"""
    percent(x::Real) -> String

Write a fraction as a whole percentage, the way the lecture tables do.
"""
function percent(x::Real)::String
    return string(round(Int, 100 * x, RoundNearestTiesUp), "%")
end

@testset "the week 14 lectures have three objectives, three takeaways, and their sections in order" begin
    check_lecture(L14A_LECTURE_PATH, ["## Example", "## Learn from Pairs", "## Collapse", "## The InfoNCE Loss",
        "## What the Gradient Does", "## The Choices That Matter", "## What Did the Encoder Learn?", "## Summary"])
    check_lecture(L14C_LECTURE_PATH, ["## Example", "## Predict the Embedding, Not the Measurement",
        "## Prevent Collapse without Negatives", "## Roll the Embedding Forward", "## What Did the JEPA Learn?",
        "## Three Ways to Learn without Labels", "## Summary"])
end

@testset "the L14a lecture table comes from the L14a example" begin
    lecture = lecture_text(L14A_LECTURE_PATH)
    table = L14A_EXAMPLE.accuracies
    names = ["Raw pixels", "Embedding, trained without negatives", "Embedding, trained with negatives"]
    for i ∈ 1:3
        @test occursin("| $(names[i]) | $(percent(table.centered_digits[i])) | $(percent(table.shifted_digits[i])) |", lecture)
    end
    @test L14A_EXAMPLE.similarities[1] > 0.99 # the lecture says that the mean similarity is above 0.99
    @test L14A_EXAMPLE.alignment_history[end] < 0.01 # and that the loss falls close to zero in ten passes
end

@testset "the InfoNCE gradient of the L14a lecture matches finite differences" begin
    rng = L14A_EXAMPLE.Xoshiro(1)
    (z, candidates, τ) = (randn(rng, 8), randn(rng, 8, 5), 0.3)
    loss = z -> -(candidates[:, 1]' * z) / τ + log(sum(exp.(candidates' * z ./ τ)))
    p = exp.(candidates' * z ./ τ) ./ sum(exp.(candidates' * z ./ τ))
    pull = (1 - p[1]) .* candidates[:, 1]
    push_away = candidates[:, 2:5] * p[2:5]
    for i ∈ 1:8
        step = zeros(8)
        step[i] = 1e-6
        slope = (loss(z .+ step) - loss(z .- step)) / 2e-6
        @test isapprox(-slope, (pull[i] - push_away[i]) / τ; atol = 1e-6)
    end
end

@testset "the L14a example text about the neighbors agrees with its results" begin
    labels = L14A_EXAMPLE.labels[L14A_EXAMPLE.training[L14A_EXAMPLE.neighbors]]
    @test sort(labels[:, 1, 1]) == [7, 7, 7, 9] # by raw pixels, the neighbors of the shifted 1
    @test labels[:, 2, 1] == [1, 1, 1, 1] # by embedding
    @test sort(labels[:, 2, 2]) == [3, 3, 3, 5] # one neighbor of the shifted 3 is a 5
end

@testset "the L14c lecture numbers come from the L14c example" begin
    lecture = lecture_text(L14C_LECTURE_PATH)
    table = L14C_EXAMPLE.comparison
    for (quantity, values) ∈ (("liquid", table.R²_liquid), ("wall", table.R²_wall))
        numbers = join([percent(max(v, 0.0)) for v ∈ values], " | ")
        @test occursin("| Explained variance of the $(quantity) temperature | $(numbers) |", lecture)
    end
    @test round(Int, L14C_EXAMPLE.group_variance[2] / L14C_EXAMPLE.group_variance[1]) == 8 # "about eight times"
    @test round(Int, L14C_EXAMPLE.errors.JEPA[3]) == 2 # "about 2 °C"
    @test round(Int, L14C_EXAMPLE.errors.hold_start[3]) == 13 # "about 13 °C"
end

@testset "a larger embedding lets the autoencoder find the tank, as the L14c lecture says" begin
    E = L14C_EXAMPLE
    larger = E.build_autoencoder(E.Xoshiro(5820); embedding_dimension = 4)
    E.train_model!(E.reconstruction_loss, larger, E.training_runs; epochs = 100)
    weights = E.fit_readout(larger.encoder(reshape(E.training_runs.readings, 20, :)), reshape(E.training_runs.states, 2, :))
    predicted = E.apply_readout(weights, larger.encoder(reshape(E.test_runs.readings, 20, :)))
    truth = reshape(E.test_runs.states, 2, :)
    @test E.r_squared(predicted[1, :], truth[1, :]) > 0.9
    @test E.r_squared(predicted[2, :], truth[2, :]) > 0.9
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK14))
end
