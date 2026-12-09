# instructor/validation/week-00/runtests.jl
include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
using Test

const WEEK00 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-00"))
const W0A_NOTEBOOK = joinpath(WEEK00, "W0a", "CHEME-5820-W0a-Onboarding-SystemCheck-Spring-2027.ipynb")

# Run the notebook at the top level, before the test sets read its variables -
const W0A_WORKSPACE = run_notebook(W0A_NOTEBOOK;
    substitutions = ["do_you_see_the_histogram = false" => "do_you_see_the_histogram = true"])

@testset "W0a system check runs end to end" begin
    workspace = W0A_WORKSPACE
    @test workspace.message_that_we_get == "Hello World!"
    @test length(workspace.samples) == 10_000
end

@testset "week 0 names this course" begin
    for path in (W0A_NOTEBOOK, joinpath(WEEK00, "README.md"), joinpath(WEEK00, "W0a", "Include.jl"))
        text = read(path, String)
        @test !occursin("5800", text)
        @test !occursin("Fall 2026", text)
    end
    @test occursin("CHEME 5820", read(W0A_NOTEBOOK, String))
end
