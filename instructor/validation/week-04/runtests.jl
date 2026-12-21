# instructor/validation/week-04/runtests.jl
#
# Runs every week 4 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-04/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using DataFrames, JLD2, LinearAlgebra, Statistics

const WEEK04 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-04"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables -
const L4C_LECTURE = run_notebook(joinpath(WEEK04, "L4c", "CHEME-5820-L4c-Lecture-KernelFunctions-Spring-2027.ipynb"))
const L4C_EXAMPLE = run_notebook(joinpath(WEEK04, "L4c", "CHEME-5820-L4c-Example-FirmSimilarityScores-Spring-2027.ipynb"))
const L4C_DERIVATION = run_notebook(joinpath(WEEK04, "L4c", "CHEME-5820-L4c-Derivation-CovarianceRedux-Spring-2027.ipynb"))
const L4C_ADVANCED = run_notebook(joinpath(WEEK04, "L4c", "CHEME-5820-L4c-Advanced-MercerTheorem-Spring-2027.ipynb"))
const L4D = run_notebook(joinpath(WEEK04, "L4d", "CHEME-5820-L4d-Lab-KernelRegression-Spring-2027.ipynb");
    substitutions = CHECKIN)
const L4D_NUMBER = L4D.checkin_number(4821)

@testset "L4c firm similarity example" begin
    X = L4C_EXAMPLE.X
    @test L4C_EXAMPLE.Σ̂ ≈ 252 .* cov(X) # the annualized empirical covariance matrix
    @test issorted(L4C_EXAMPLE.λ, rev = true)
    C = L4C_EXAMPLE.C
    @test C ≈ transpose(C)
    @test all(diag(C) .≈ 1.0) # the squared exponential kernel gives k(x, x) = 1
    @test issorted(L4C_EXAMPLE.λ_k, rev = true)
    @test minimum(L4C_EXAMPLE.λ_k) > -1e-8 # a valid kernel gives a positive semidefinite Gram matrix
end

@testset "L4d kernel regression lab" begin
    @test L4D.my_ticker == "UPS"
    for error in (L4D.kernel_error_train, L4D.kernel_error_test, L4D.linear_error_test)
        @test isfinite(error)
        @test error > 0
    end
    @test L4D.kernel_error_train < L4D.kernel_error_test # the kernel model fits its training days best

    # the check-in number: the SPY price on one trading day of the market file -
    market = load(joinpath(WEEK04, "data", "sp500-daily-vwap-2014-2024.jld2"))["dataset"]
    spy = market["SPY"]
    day = checkin_case(4821, nrow(spy))
    @test L4D_NUMBER == round(spy[day, :volume_weighted_average_price]; digits = 3)
    @test_throws ArgumentError L4D.checkin_number(0)
end

@testset "week 4 links only to files that exist" begin
    for (root, _, names) in walkdir(WEEK04)
        for name in names
            if endswith(name, ".ipynb") || endswith(name, ".md")
                text = read(joinpath(root, name), String)
                @test !occursin("CHEME-5660-L7a", text)
                @test !occursin("Kernerlized", text)
            end
        end
    end
end

@testset "week 4 names this course and term" begin
    files = String[]
    for (root, _, names) in walkdir(WEEK04)
        for name in names
            if endswith(name, ".ipynb") || endswith(name, ".jl")
                push!(files, joinpath(root, name))
            end
        end
    end
    @test length(files) >= 8
    for path in files
        text = read(path, String)
        @test !occursin("Spring 2026", text)
        @test !occursin("Spring-2026", text)
        @test !occursin("pwd()", text)
        @test !occursin("varnerlab.github.io/VLDataScienceMachineLearningPackage.jl", text)
    end
end

@testset "week 4 keeps the fixes to the 2026 text" begin
    example = read(joinpath(WEEK04, "L4c", "CHEME-5820-L4c-Example-FirmSimilarityScores-Spring-2027.ipynb"), String)
    @test !occursin("get the largest eigenvector", example) # both cells take the eigenvector at index_to_explore = 3
    @test !occursin("j-th columns of X\\n", example) # the kernel acts on the columns of the centered matrix X̃
end
