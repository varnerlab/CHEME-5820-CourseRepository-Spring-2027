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
