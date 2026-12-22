# instructor/validation/week-16/runtests.jl
#
# Runs every week 16 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-16/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
using Test
using DataFrames, Statistics
import JSON

const WEEK16 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-16"))

# Run the example at the top level, before the test sets read its variables -
const L16A_LECTURE_PATH = joinpath(WEEK16, "L16a", "CHEME-5820-L16a-Lecture-PlanningWithWorldModels-Spring-2027.ipynb")
const L16A_EXAMPLE = run_notebook_timed(joinpath(WEEK16, "L16a", "CHEME-5820-L16a-Example-PlanTankTemperature-Spring-2027.ipynb"))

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

@testset "the L16a lecture has three objectives, three takeaways, and its sections in order" begin
    check_lecture(L16A_LECTURE_PATH, ["## Example", "## Fast and Slow Decisions", "## The Planning Problem",
        "## Search for a Plan", "## Plan Again", "## When the Planner Fools Itself", "## Goals in the Embedding", "## Summary"])
end

@testset "the L16a lecture numbers come from the L16a example" begin
    lecture = lecture_text(L16A_LECTURE_PATH)
    table = L16A_EXAMPLE.costs
    for (i, name) ∈ enumerate(("up to 0.6, as in the training data", "up to 1.0"))
        row = "| $(name) | $(round(Int, table.predicted_final_temperature[i])) °C | $(round(Int, table.true_final_temperature[i])) °C " *
            "| $(round(Int, table.predicted_cost[i])) | $(round(Int, table.true_cost[i])) |"
        @test occursin(row, lecture)
    end
    settings = L16A_EXAMPLE.plan.settings
    @test all(settings[1:25] .> 0.599) && all(settings[26:end] .< 0.45) # full heat for 25 minutes, then less
    @test abs(L16A_EXAMPLE.planned_run[end] - 55) < 2 # "within 2 °C of the target"
    @test round(Int, 55 - L16A_EXAMPLE.constant_run[end]) == 8 # "about 8 °C below it"
    @test 55 - minimum(L16A_EXAMPLE.single_run) > 13 # "loses more than 13 °C"
    @test round(Int, 55 - minimum(L16A_EXAMPLE.replanned.temperatures)) == 4 # "loses about 4 °C"
    costs = L16A_EXAMPLE.plan.costs
    @test costs[5] - costs[end] < 0.5 # the search settles after about five iterations
end

@testset "the L16a example uses the tank and the model of the L14c example" begin
    week14 = joinpath(WEEK16, "..", "week-14", "L14c", "src")
    for file ∈ ("HeatedTank.jl", "JEPA.jl")
        @test read(joinpath(WEEK16, "L16a", "src", file)) == read(joinpath(week14, file))
    end
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK16))
end

# Check the L16b handout and run the solution in a fresh module -
const L16B_STUDENT = joinpath(WEEK16, "L16b", "CHEME-5820-L16b-Lab-FeedPlanning-Spring-2027.ipynb")
const L16B_SOLUTION = joinpath(WEEK16, "L16b", "CHEME-5820-L16b-Lab-FeedPlanningSolution-Spring-2027.ipynb")
const L16B = run_notebook_timed(L16B_SOLUTION; substitutions = ["session_code = 0" => "session_code = 10^3"])

const L16B_STUBS = Module(:Student)
Base.include(L16B_STUBS, joinpath(WEEK16, "L16b", "src", "Compute.jl"))

@testset "L16b notebooks and check-in" begin

    # Both notebooks carry the three activities and finish with the standard cell -
    for path ∈ (L16B_STUDENT, L16B_SOLUTION)

        # Check the distributed file before any cell runs -
        structure = lab_structure(path)
        @test structure.activities == 3
        @test structure.last_code_cell == CHECKIN_CELL
        @test structure.outputs == 0
    end

    # Each unfinished function must stop at its own TODO -
    student = L16B_STUBS
    @test_throws ArgumentError L16B.checkin_number(0)
    @test_throws ErrorException student.L16bPlanning.schedule(zeros(40), zeros(16), 0.006)
    @test_throws ErrorException student.L16bPlanning.early_mass(ones(8), zeros(200))
    @test_throws ErrorException student.L16bPlanning.select_plan([1], [0.5], 0.6)
    @test isfinite(L16B.checkin_number(10^3))
end

@testset "L16b fixed charge and independent temperature check" begin

    # Confirm the checkpoint and the last measurement available to the search -
    checkpoint = joinpath(WEEK16, "..", "week-14", "L14d", "data", "reactor-jepa.jld2")
    @test read(checkpoint) == read(joinpath(WEEK16, "L16b", "data", "reactor-jepa.jld2"))
    @test length(L16B.record.T) == 241 # time zero plus six observations per minute
    @test L16B.record.minutes[end] ≈ 40

    # Check uniqueness, pump capacity and the total charge of every candidate -
    planner = L16B.L16bPlanning
    @test allunique(L16B.patterns)
    @test all(f -> all(x -> x == 0 || x == L16B.rate, f), L16B.schedules)
    @test all(f -> sum(f) ≈ sum(L16B.recipe), L16B.schedules)
    @test_throws ArgumentError planner.schedule(L16B.prefix, ones(16), L16B.rate)
    @test_throws ArgumentError planner.schedule(L16B.prefix, vcat(9, zeros(15)), L16B.rate)
    @test planner.select_plan([10, 5, 5], [0.61, 0.6, 0.6], 0.6) == 2
    @test planner.early_mass(fill(40.0, 8), zeros(200)) == 0
    @test planner.early_mass(ones(8), L16B.recipe) > planner.early_mass([zeros(7); 1], L16B.recipe)

    # The schedule must win in the model and fail in the simulator -
    best = L16B.best
    @test L16B.scores[best] == maximum(L16B.scores[L16B.peaks .<= L16B.tolerance])
    @test findall(==(1), L16B.patterns[best]) == [1:8; 13] # the last pulse begins at minute 160
    recipe, selected = L16B.checks
    @test selected.score > recipe.score
    @test recipe.peak <= L16B.tolerance
    @test L16B.peaks[best] <= L16B.tolerance < selected.peak
    @test selected.deviation < -L16B.tolerance && 170 < selected.minute <= 180
    @test selected.peak ≈ maximum(selected.intervals)
end
