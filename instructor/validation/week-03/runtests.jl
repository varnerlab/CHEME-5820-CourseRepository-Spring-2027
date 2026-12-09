# instructor/validation/week-03/runtests.jl
#
# Runs every week 3 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-03/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using JLD2, LinearAlgebra, Random

const WEEK03 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-03"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# The L3b reference solution, for the tests of the student functions -
const L3B_SOLUTION = joinpath(WEEK03, "L3b", "src", "Compute-solution.jl")
include(L3B_SOLUTION)

# Run every notebook at the top level, before the test sets read its variables -
const L3A_LECTURE = run_notebook(joinpath(WEEK03, "L3a", "CHEME-5820-L3a-Lecture-SoftmaxRegression-Spring-2027.ipynb"))
const L3A_EXAMPLE = run_notebook(joinpath(WEEK03, "L3a", "CHEME-5820-L3a-Example-SoftmaxDigits-Spring-2027.ipynb"))
const L3B = run_notebook(joinpath(WEEK03, "L3b", "CHEME-5820-L3b-Lab-SoftmaxVersusOneVersusRest-Spring-2027.ipynb");
    substitutions = CHECKIN, preload = [L3B_SOLUTION])
const L3B_NUMBER = L3B.checkin_number(4821)
const L3C_LECTURE = run_notebook(joinpath(WEEK03, "L3c", "CHEME-5820-L3c-Lecture-CalibrationAndDecisions-Spring-2027.ipynb"))
const L3C_EXAMPLE = run_notebook(joinpath(WEEK03, "L3c", "CHEME-5820-L3c-Example-OverconfidentDigits-Spring-2027.ipynb"))

@testset "L3a softmax regression example" begin
    @test L3A_EXAMPLE.test_accuracy > 0.85
    @test L3A_EXAMPLE.training_loss[end] < L3A_EXAMPLE.training_loss[1] # the loss decreases over the passes
    @test size(L3A_EXAMPLE.model.W) == (10, 28 * 28 + 1) # ten classes, 784 pixels and a bias
end

@testset "L3b solution functions" begin
    S = L3bSoftmax
    @test S.softmax([1000.0, 1000.0]) == [0.5, 0.5] # no overflow
    @test sum(S.softmax(randn(Xoshiro(1), 10))) ≈ 1.0
    X_any = hcat(randn(Xoshiro(2), 4, 2), ones(4)) # any data, with a last column of ones
    @test S.cross_entropy_loss(X_any, [1, 2, 3, 1], zeros(3, 3), 0.0) ≈ log(3)

    # the gradient matches a central difference on a 5-point, 2-feature, 3-class problem -
    X = hcat(randn(Xoshiro(3), 5, 2), ones(5))
    labels = [1, 2, 3, 2, 1]
    W = randn(Xoshiro(4), 3, 3)
    λ = 0.1
    h = 1e-6
    G = S.softmax_gradient(X, labels, W, λ)
    for k in 1:3
        for j in 1:3
            W_plus = copy(W)
            W_plus[k, j] += h
            W_minus = copy(W)
            W_minus[k, j] -= h
            estimate = (S.cross_entropy_loss(X, labels, W_plus, λ) - S.cross_entropy_loss(X, labels, W_minus, λ)) / (2h)
            @test abs(G[k, j] - estimate) < 1e-6
        end
    end

    # the penalty leaves out the bias column -
    W_bias = zeros(3, 3)
    W_bias[:, 3] .= 5.0
    @test S.cross_entropy_loss(X, labels, W_bias, 1.0) ≈ S.cross_entropy_loss(X, labels, W_bias, 0.0)
    @test S.softmax_gradient(X, labels, W_bias, 1.0) ≈ S.softmax_gradient(X, labels, W_bias, 0.0)
end

@testset "L3b ships stubs for the student functions" begin
    stub_path = joinpath(WEEK03, "L3b", "src", "Compute.jl")
    @test occursin("not implemented yet", read(stub_path, String))
    sandbox = Module(:L3bStubSandbox)
    Base.include(sandbox, stub_path)
    S = sandbox.L3bSoftmax
    X = [1.0 0.0 1.0; 0.0 1.0 1.0]
    @test_throws ErrorException S.softmax([1.0, 2.0])
    @test_throws ErrorException S.cross_entropy_loss(X, [1, 2], zeros(2, 3), 0.0)
    @test_throws ErrorException S.softmax_gradient(X, [1, 2], zeros(2, 3), 0.0)
    @test_throws ErrorException S.train_softmax(X, [1, 2], 2) # the supplied trainer calls the student gradient
end

@testset "L3b softmax against one-versus-rest" begin
    @test L3B.largest_difference < 1e-6
    @test L3B.softmax_accuracy > 0.85
    @test L3B.ovr_accuracy > 0.8
    @test L3B.softmax_time < 120.0 # each training finishes in under two minutes
    @test L3B.ovr_time < 120.0
    @test maximum(abs.(L3B.softmax_sums .- 1.0)) < 1e-12
    @test maximum(abs.(L3B.ovr_sums .- 1.0)) > 0.1
    @test sum(L3B.C_softmax) == 2000
    @test sum(L3B.C_ovr) == 2000
    @test size(L3B.comparison_table, 1) == 2
    data = load(joinpath(WEEK03, "data", "mnist-digits-1000.jld2"))
    k = findall(data["split"] .== "test")[checkin_case(4821, 2000)]
    @test L3B_NUMBER == round(sum(Float64.(data["images"][:, :, k])) / 784 / 255; digits = 3)
end

@testset "L3c temperature scaling repairs an overconfident model" begin
    @test L3C_EXAMPLE.fitted_temperature > 1.0 # the model is overconfident
    @test L3C_EXAMPLE.ece_after < L3C_EXAMPLE.ece_before
    @test L3C_EXAMPLE.accuracy_after == L3C_EXAMPLE.accuracy_before # the predicted classes do not change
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
