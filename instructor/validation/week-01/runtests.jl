# instructor/validation/week-01/runtests.jl
#
# Runs every week 1 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-01/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # checkin_case and the datasets, for the expected values
using Test, Random, Statistics

const WEEK01 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-01"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# A fresh download has no output folders, because git and the bundle builder drop empty folders.
# Delete them here, so that the test shows that each Include.jl creates its own -
for folder in (joinpath(WEEK01, "L1c", "tmp"), joinpath(WEEK01, "L1c", "frames"), joinpath(WEEK01, "L1d", "tmp"))
    rm(folder; force = true, recursive = true)
end

# Run every notebook at the top level, before the test sets read its variables -
const L1B = run_notebook(joinpath(WEEK01, "L1b", "CHEME-5820-L1b-Lab-SetupAndSystemCheck-Spring-2027.ipynb");
    substitutions = vcat(["my_netid = nothing" => "my_netid = \"abc123\""], CHECKIN))
const L1C_NOTEBOOKS = [
    "CHEME-5820-L1c-Lecture-KMeans-Spring-2027.ipynb",
    "CHEME-5820-L1c-Example-KMeansCustomerSpending-Spring-2027.ipynb",
    "CHEME-5820-L1c-Advanced-CHIScore-Spring-2027.ipynb",
    "CHEME-5820-L1c-Advanced-SilhouetteScore-Spring-2027.ipynb",
]
const L1C = [run_notebook(joinpath(WEEK01, "L1c", name)) for name in L1C_NOTEBOOKS]
const L1D_STUDENT = run_notebook(joinpath(WEEK01, "L1d", "CHEME-5820-L1d-Lab-KMeansHeartFailure-Spring-2027.ipynb");
    substitutions = CHECKIN)
const L1D_SOLUTION = run_notebook(joinpath(WEEK01, "L1d", "CHEME-5820-L1d-Lab-KMeansHeartFailureSolution-Spring-2027.ipynb");
    substitutions = CHECKIN)
const L1D_ALGORITHM = run_notebook(joinpath(WEEK01, "L1d", "CHEME-5820-L1d-Algorithm-KMeans-Spring-2027.ipynb"))

# The check-in numbers, computed at the top level for the same reason -
const L1B_NUMBER = L1B.checkin_number(4821)
const L1D_NUMBER = L1D_STUDENT.checkin_number(4821)
const L1B_GREETING = L1B.greetings("abc123")
const L1B_EMPTY_NETID = try
    L1B.greetings(nothing)
    ""
catch error
    sprint(showerror, error)
end

@testset "L1b setup lab" begin
    @test L1B.my_netid == "abc123"
    @test L1B_GREETING == "Hello, abc123!"
    @test occursin("NetID", L1B_EMPTY_NETID) # a student who skips the edit gets a message, not a MethodError
    @test size(L1B.X) == (10_000, 2)
    @test L1B_NUMBER == round(mean(randn(Xoshiro(4821), 10_000)); digits = 3)
end

@testset "L1c K-means example" begin
    example = L1C[2]
    @test isfile(joinpath(WEEK01, "L1c", "tmp", "data-1.jld2")) # verbose clustering wrote its iterations
    @test isdir(joinpath(WEEK01, "L1c", "frames"))
    @test length(example.result.assignments) == 200
    @test sort(unique(example.result.assignments)) == collect(1:example.K)
    @test size(example.performance_array_silhouette) == (9, 2)
end

@testset "L1d K-means lab" begin
    for workspace in (L1D_STUDENT, L1D_SOLUTION)
        @test length(workspace.result.assignments) == 299
        @test size(workspace.D) == (299, 12) # the death_event label is left out of the clustering
        @test isfile(joinpath(WEEK01, "L1d", "tmp", "data-1.jld2"))
    end
    @test L1D_STUDENT.result.assignments == L1D_SOLUTION.result.assignments # both notebooks seed the same start
    expected = round(MyHeartDiseaseClinicalDataset()[checkin_case(4821, 299), :serum_creatinine]; digits = 3)
    @test L1D_NUMBER == expected
end

@testset "week 1 names this course and term" begin
    files = String[joinpath(WEEK01, "README.md")]
    for (root, _, names) in walkdir(WEEK01)
        for name in names
            if endswith(name, ".ipynb") || name == "Include.jl"
                push!(files, joinpath(root, name))
            end
        end
    end
    @test length(files) >= 11
    for path in files
        text = read(path, String)
        @test !occursin("Spring 2026", text)
        @test !occursin("Spring-2026", text)
        @test !occursin("pwd()", text)
    end
end
