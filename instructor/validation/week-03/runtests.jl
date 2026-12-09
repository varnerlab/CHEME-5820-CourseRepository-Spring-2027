# instructor/validation/week-03/runtests.jl
#
# Runs every week 3 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-03/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test

const WEEK03 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-03"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables -
const L3A_LECTURE = run_notebook(joinpath(WEEK03, "L3a", "CHEME-5820-L3a-Lecture-SoftmaxRegression-Spring-2027.ipynb"))
const L3A_EXAMPLE = run_notebook(joinpath(WEEK03, "L3a", "CHEME-5820-L3a-Example-SoftmaxDigits-Spring-2027.ipynb"))

@testset "L3a softmax regression example" begin
    @test L3A_EXAMPLE.test_accuracy > 0.85
    @test L3A_EXAMPLE.training_loss[end] < L3A_EXAMPLE.training_loss[1] # the loss decreases over the passes
    @test size(L3A_EXAMPLE.model.W) == (10, 28 * 28 + 1) # ten classes, 784 pixels and a bias
end

@testset "week 3 names this course and term" begin
    files = String[]
    for (root, _, names) in walkdir(WEEK03)
        for name in names
            if endswith(name, ".ipynb") || endswith(name, ".jl")
                push!(files, joinpath(root, name))
            end
        end
    end
    @test length(files) >= 3
    for path in files
        text = read(path, String)
        @test !occursin("Spring 2026", text)
        @test !occursin("Spring-2026", text)
        @test !occursin("pwd()", text)
    end
end
