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
const L4A_LECTURE = run_notebook(joinpath(WEEK04, "L4a", "CHEME-5820-L4a-Lecture-KernelFunctions-Spring-2027.ipynb"))
const L4A_EXAMPLE = run_notebook(joinpath(WEEK04, "L4a", "CHEME-5820-L4a-Example-FirmSimilarityScores-Spring-2027.ipynb"))
const L4A_DERIVATION = run_notebook(joinpath(WEEK04, "L4a", "CHEME-5820-L4a-Derivation-CovarianceRedux-Spring-2027.ipynb"))
const L4A_ADVANCED = run_notebook(joinpath(WEEK04, "L4a", "CHEME-5820-L4a-Advanced-MercerTheorem-Spring-2027.ipynb"))
const L4B = run_notebook(joinpath(WEEK04, "L4b", "CHEME-5820-L4b-Lab-KernelRegression-Spring-2027.ipynb");
    substitutions = CHECKIN)
const L4B_NUMBER = L4B.checkin_number(4821)
const L4C_LECTURE = run_notebook(joinpath(WEEK04, "L4c", "CHEME-5820-L4c-Lecture-KNNClassification-Spring-2027.ipynb"))
const L4C_EXAMPLE = run_notebook(joinpath(WEEK04, "L4c", "CHEME-5820-L4c-Example-KernelizedKNN-Spring-2027.ipynb"))
const L4C_ADVANCED = run_notebook(joinpath(WEEK04, "L4c", "CHEME-5820-L4c-Advanced-ConcentrationOfDistances-Spring-2027.ipynb"))
const L4D = run_notebook(joinpath(WEEK04, "L4d", "CHEME-5820-L4d-Lab-KNNBiodegradation-Spring-2027.ipynb");
    substitutions = CHECKIN)
const L4D_NUMBER = L4D.checkin_number(4821)

@testset "L4a firm similarity example" begin
    X = L4A_EXAMPLE.X
    @test L4A_EXAMPLE.Σ̂ ≈ 252 .* cov(X) # the annualized empirical covariance matrix
    @test issorted(L4A_EXAMPLE.λ, rev = true)
    C = L4A_EXAMPLE.C
    @test C ≈ transpose(C)
    @test all(diag(C) .≈ 1.0) # the squared exponential kernel gives k(x, x) = 1
    @test issorted(L4A_EXAMPLE.λ_k, rev = true)
    @test minimum(L4A_EXAMPLE.λ_k) > -1e-8 # a valid kernel gives a positive semidefinite Gram matrix
end

@testset "L4b kernel regression lab" begin
    @test L4B.my_ticker == "UPS"
    for error in (L4B.kernel_error_train, L4B.kernel_error_test, L4B.linear_error_test)
        @test isfinite(error)
        @test error > 0
    end
    @test L4B.kernel_error_train < L4B.kernel_error_test # the kernel model fits its training days best

    # the check-in number: the SPY price on one trading day of the market file -
    market = load(joinpath(WEEK04, "data", "sp500-daily-vwap-2014-2024.jld2"))["dataset"]
    spy = market["SPY"]
    day = checkin_case(4821, nrow(spy))
    @test L4B_NUMBER == round(spy[day, :volume_weighted_average_price]; digits = 3)
    @test_throws ArgumentError L4B.checkin_number(0)
end

@testset "L4c kernelized KNN votes with the most similar neighbors" begin
    test = L4C_EXAMPLE.test
    model = L4C_EXAMPLE.model
    accuracy = sum(L4C_EXAMPLE.ŷ_KNN .== L4C_EXAMPLE.y_KNN) / length(L4C_EXAMPLE.y_KNN)

    # the 2026 example ranked the RBF similarity as a distance, so it voted with the farthest neighbors -
    farthest = zeros(size(test, 1))
    for i ∈ 1:size(test, 1)
        farthest[i] = classify(test[i, 1:2], model; reverse = false)
    end
    accuracy_farthest = sum(farthest .== test[:, 3]) / size(test, 1)
    @test accuracy > accuracy_farthest
    @test accuracy > 0.75
end

@testset "L4d KNN biodegradation lab" begin
    qsar = MyQSARBiodegradationDataset()

    # Class 2 marks the 356 readily biodegradable chemicals, which the lab labels 1 -
    labels = vcat([row.y for row in L4D.training], [row.y for row in L4D.test])
    @test length(labels) == 1055
    @test count(labels .== 1) == 356
    @test count(labels .== 1) == count(qsar.Class .== 2)

    # the sweep table is sorted by accuracy, best first -
    results = L4D.knn_sweep_results
    @test issorted(results.accuracy, rev = true)
    @test results.accuracy[1] == maximum(results.accuracy)
    @test 0 < L4D.accuracy_KNN <= 1

    # the check-in number: descriptor V1 of one chemical -
    @test L4D_NUMBER == round(qsar[checkin_case(4821, 1055), :V1]; digits = 3)
    @test_throws ArgumentError L4D.checkin_number(0)
end

@testset "week 4 links only to files that exist" begin
    for (root, _, names) in walkdir(WEEK04)
        for name in names
            if endswith(name, ".ipynb") || endswith(name, ".md")
                text = read(joinpath(root, name), String)
                @test !occursin("CHEME-5660-L7a", text)
                @test !occursin("Kernerlized", text)
                if occursin(joinpath("week-04", "L4c"), root)
                    @test !occursin("src/Compute.jl", text)
                end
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
    @test length(files) >= 15
    for path in files
        text = read(path, String)
        @test !occursin("Spring 2026", text)
        @test !occursin("Spring-2026", text)
        @test !occursin("pwd()", text)
        @test !occursin("varnerlab.github.io/VLDataScienceMachineLearningPackage.jl", text)
    end
end

@testset "week 4 keeps the fixes to the 2026 text" begin
    example = read(joinpath(WEEK04, "L4a", "CHEME-5820-L4a-Example-FirmSimilarityScores-Spring-2027.ipynb"), String)
    @test !occursin("get the largest eigenvector", example) # both cells take the eigenvector at index_to_explore = 3
    @test !occursin("j-th columns of X\\n", example) # the kernel acts on the columns of the centered matrix X̃
    lecture = read(joinpath(WEEK04, "L4c", "CHEME-5820-L4c-Lecture-KNNClassification-Spring-2027.ipynb"), String)
    @test !occursin("mC + 1", lecture) # K = mC + 1 does not rule out ties for three or more classes
    @test !occursin("1053964) is a", lecture) # the background sentence names its subject
end
