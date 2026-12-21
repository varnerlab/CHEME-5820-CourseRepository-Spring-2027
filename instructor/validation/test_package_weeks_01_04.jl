# instructor/validation/test_package_weeks_01_04.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Test, Random, LinearAlgebra, Statistics

@testset "week 1 to 4 datasets" begin
    @test size(MyHeartDiseaseClinicalDataset()) == (299, 13)
    @test size(MyKaggleCustomerSpendingDataset()) == (200, 5)
    @test size(MyQSARBiodegradationDataset()) == (1055, 42)
end

@testset "K-means separates two distant groups" begin
    rng = Xoshiro(1)
    X = vcat(randn(rng, 50, 2) .+ 5.0, randn(rng, 50, 2) .- 5.0)
    model = build(MyNaiveKMeansClusteringAlgorithm,
        (maxiter = 100, dimension = 2, number_of_points = 100, K = 2, ϵ = 1e-6, scale_factor = 1.0))
    model.centroids = Dict(1 => [1.0, 1.0], 2 => [-1.0, -1.0]) # fixed start, so the test does not depend on the random one
    result = cluster(X, model)
    @test result.assignments == vcat(fill(1, 50), fill(2, 50))
    @test result.loopcount <= 100
end

@testset "K-means restarts start from data points and keep the lowest energy" begin
    rng = Xoshiro(7)
    centers = [0.0 0.0; 6.0 0.0; 0.0 6.0; 6.0 6.0; 3.0 3.0]
    X = zeros(100, 2)
    group = zeros(Int, 100)
    for i ∈ 1:100
        group[i] = 1 + (i - 1) ÷ 20
        X[i, :] = centers[group[i], :] .+ 0.2 .* randn(rng, 2)
    end
    for seed ∈ 1:5
        Random.seed!(seed)
        result = cluster_with_restarts(X, 5; number_of_restarts = 10)
        @test sort([count(==(k), result.assignments) for k ∈ 1:5]) == fill(20, 5) # no empty cluster
        for g ∈ 1:5 # each group lands in one cluster
            @test length(unique(result.assignments[group .== g])) == 1
        end
        expected_energy = 0.0
        for i ∈ 1:100
            expected_energy += sum((X[i, :] .- result.centroids[result.assignments[i]]) .^ 2)
        end
        @test result.energy ≈ expected_energy
    end
    @test_throws ArgumentError cluster_with_restarts(X, 101)
    @test_throws ArgumentError cluster_with_restarts(X, 2; number_of_restarts = 0)
    @test_throws ArgumentError cluster_with_restarts([NaN 0.0; 1.0 1.0; 2.0 2.0], 2) # data with a NaN entry
    @test_throws ArgumentError cluster_with_restarts([Inf 0.0; 1.0 1.0; 2.0 2.0], 2) # data with an Inf entry
end

@testset "KNN votes with the nearest neighbors" begin
    X = [0.0 0.0; 0.1 0.0; 5.0 5.0; 5.1 5.0]
    y = [1, 1, -1, -1]
    distance = (a, b) -> norm(a - b)
    similarity = (a, b) -> exp(-norm(a - b)^2)
    knn = build(MyKNNClassificationModel, (K = 2, features = X, labels = y, d = distance))
    weighted = build(MyWeightedKernelizedKNNClassificationModel, (K = 2, features = X, labels = y, k = similarity))
    @test classify([0.05, 0.0], knn) == 1
    @test classify([0.05, 0.0], weighted) == 1 # the 2026 code returned -1 here
    @test classify([5.05, 5.0], weighted) == -1
end

@testset "softmax regression" begin
    rng = Xoshiro(2)
    centers = [0.0 0.0; 10.0 0.0; 0.0 10.0]
    X = vcat([randn(rng, 40, 2) .+ centers[k:k, :] for k in 1:3]...)
    labels = repeat(1:3; inner = 40)
    model = build(MySoftmaxRegressionClassificationModel, (number_of_features = 2, number_of_classes = 3,
        learning_rate = 0.1, λ = 0.0, maxiter = 50, batchsize = 16, seed = 1234))
    @test all(model.W .== 0.0)
    learn(X, labels, model)
    P = classify(X, model)
    @test size(P) == (120, 3)
    @test all(isapprox.(sum(P; dims = 2), 1.0))
    @test mean(argmax.(eachrow(P)) .== labels) == 1.0
    hot = classify(X, model; temperature = 1.0e6)
    @test maximum(abs.(hot .- 1 / 3)) < 0.01 # a high temperature flattens every row toward uniform
    @test argmax.(eachrow(hot)) == argmax.(eachrow(P)) # temperature never changes the predicted class
    again = build(MySoftmaxRegressionClassificationModel, (number_of_features = 2, number_of_classes = 3,
        learning_rate = 0.1, λ = 0.0, maxiter = 50, batchsize = 16, seed = 1234))
    learn(X, labels, again)
    @test again.W == model.W # the same seed gives the same model on every laptop
end

@testset "the course package names no earlier term" begin
    package_source = joinpath(@__DIR__, "..", "..", "code", "src")
    for file in filter(name -> endswith(name, ".jl"), readdir(package_source))
        text = read(joinpath(package_source, file), String)
        @test !occursin("Spring 2026", text) # every bundle ships the package source
        @test !occursin("Fall 2026", text) # the CHEME 5800 term
    end
end

@testset "random orders are the same in every Julia version" begin
    # These orders come from randperm(...) in Julia 1.12, which split the data of the saved models -
    @test random_order(Xoshiro(42), 12) == [2, 3, 1, 8, 4, 11, 9, 6, 5, 12, 7, 10]
    @test random_order(MersenneTwister(42), 12) == [7, 3, 1, 9, 12, 6, 8, 11, 2, 10, 4, 5]
    Random.seed!(42)
    @test random_order(12) == [2, 3, 1, 8, 4, 11, 9, 6, 5, 12, 7, 10]
    long_order = random_order(Xoshiro(5820), 1000)
    @test long_order[1:6] == [683, 9, 126, 788, 912, 482]
    @test long_order[995:1000] == [674, 652, 609, 70, 48, 526]

    @test sort(long_order) == 1:1000 # every number appears once
    @test random_order(0) == Int[]
    @test random_order(1) == [1]
    @test_throws ArgumentError random_order(-1)
end
