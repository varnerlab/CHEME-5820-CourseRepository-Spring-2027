# instructor/validation/test_notebook_runner.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
include(joinpath(@__DIR__, "notebook_runner.jl"))
using Test
import JSON

"""Write a minimal notebook with one code cell for each source string."""
function write_fixture_notebook(path::AbstractString, sources::Vector{String})
    cells = Any[]
    for (index, source) in enumerate(sources)
        push!(cells, Dict("cell_type" => "code", "id" => "cell-$(index)", "metadata" => Dict(),
            "execution_count" => nothing, "outputs" => Any[], "source" => [source]))
    end
    write(path, JSON.json(Dict("cells" => cells, "metadata" => Dict(), "nbformat" => 4, "nbformat_minor" => 5)))
end

const FOLDER = mktempdir()
const NOTEBOOK = joinpath(FOLDER, "fixture.ipynb")
write_fixture_notebook(NOTEBOOK, ["total = 0", "for i in 1:3\n    total += i\nend",
    "flag = false", "here = @__DIR__"])
const STUB = joinpath(FOLDER, "Preloaded.jl")
write(STUB, "module Preloaded\nconst VALUE = 42\nend\n")

# Run the notebook outside the test set: on Julia 1.12, code compiled before a constant (a
# module or a function) exists warns when it reads that constant -
const PRELOADED = run_notebook(NOTEBOOK; preload = [STUB])

@testset "notebook runner" begin
    folder = FOLDER
    notebook = NOTEBOOK

    workspace = run_notebook(notebook; substitutions = ["flag = false" => "flag = true"])
    @test workspace.total == 6 # Jupyter's soft scope lets the loop update the global
    @test workspace.flag == true
    @test normpath(workspace.here) == normpath(folder) # so a cell's include(joinpath(@__DIR__, "Include.jl")) works

    # A substitution that matches no cell is an error, so a renamed variable cannot skip it silently.
    @test_throws ArgumentError run_notebook(notebook; substitutions = ["missing = 1" => "missing = 2"])

    @test PRELOADED.Preloaded.VALUE == 42
end

@testset "timed notebook run" begin
    # capture what the timed run prints -
    output_path, output_io = mktemp()
    workspace = redirect_stdout(output_io) do
        run_notebook_timed(NOTEBOOK; substitutions = ["flag = false" => "flag = true"])
    end
    close(output_io)
    printed = read(output_path, String)

    @test workspace.total == 6
    @test workspace.flag == true
    @test occursin("fixture.ipynb", printed) # the line names the notebook
    @test occursin(r"\d+\.\d s\n$", printed) # and ends with its run time in seconds
end

@testset "hidden week files" begin
    # a scratch repository with one ignored data file, ignored output folders, and a Finder file -
    repository = mktempdir()
    run(`git -C $(repository) init --quiet`)
    write(joinpath(repository, ".gitignore"), "*.jld2\n.DS_Store\nweeks/*/*/tmp/\nweeks/*/*/frames/\n")
    week = joinpath(repository, "weeks", "week-99")
    mkpath(joinpath(week, "L99a", "tmp"))
    mkpath(joinpath(week, "L99a", "frames"))
    write(joinpath(week, "L99a", "model.jld2"), "ignored, and a notebook reads it")
    write(joinpath(week, "L99a", "tmp", "checkpoint.jld2"), "an output file")
    write(joinpath(week, "L99a", "frames", "Tmp-1.jld2"), "an output file")
    write(joinpath(week, "L99a", ".DS_Store"), "written by Finder")
    write(joinpath(week, "L99a", "notes.txt"), "untracked, but not ignored")

    @test hidden_week_files(week) == ["L99a/model.jld2"]
    rm(joinpath(week, "L99a", "model.jld2"))
    @test isempty(hidden_week_files(week))
end

@testset "lab structure" begin
    # a lab with two activities, one saved output, and the check-in cell last -
    path = joinpath(FOLDER, "lab.ipynb")
    activity = "> __Discussion activity (pairs, 3 minutes):__ Predict the accuracy."
    checkin = "session_code = 0; # TODO: replace 0 with the four-digit session code on the board\n" *
        "checkin_number(session_code) # type this number into the lab check-in on Canvas"
    cells = Any[
        Dict("cell_type" => "markdown", "id" => "a", "metadata" => Dict(), "source" => [activity]),
        Dict("cell_type" => "code", "id" => "b", "metadata" => Dict(), "execution_count" => 1,
            "outputs" => Any[Dict("output_type" => "stream", "name" => "stdout", "text" => ["1"])],
            "source" => ["x = 1"]),
        Dict("cell_type" => "markdown", "id" => "c", "metadata" => Dict(), "source" => [activity]),
        Dict("cell_type" => "code", "id" => "d", "metadata" => Dict(), "execution_count" => nothing,
            "outputs" => Any[], "source" => [checkin])]
    write(path, JSON.json(Dict("cells" => cells, "metadata" => Dict(), "nbformat" => 4, "nbformat_minor" => 5)))

    structure = lab_structure(path)
    @test structure.activities == 2
    @test structure.outputs == 1
    @test structure.last_code_cell == checkin
    @test structure.last_code_cell == CHECKIN_CELL
end
