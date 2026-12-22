# instructor/validation/week-02/runtests.jl
#
# Runs every week 2 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-02/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using CSV, DataFrames, LinearAlgebra, Random

const WEEK02 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-02"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# The L2b reference solution, for the tests of the student functions -
const L2B_SOLUTION = joinpath(WEEK02, "L2b", "src", "Compute-solution.jl")
include(L2B_SOLUTION)

# Run every notebook at the top level, before the test sets read its variables -
const L2A_LECTURE = run_notebook(joinpath(WEEK02, "L2a", "CHEME-5820-L2a-Lecture-SpectralClustering-Spring-2027.ipynb"))
const L2A_EXAMPLE = run_notebook(joinpath(WEEK02, "L2a", "CHEME-5820-L2a-Example-SpectralClusteringCustomers-Spring-2027.ipynb"))
const L2B = run_notebook(joinpath(WEEK02, "L2b", "CHEME-5820-L2b-Lab-SpectralClustering-Spring-2027.ipynb");
    substitutions = CHECKIN, preload = [L2B_SOLUTION])
const L2B_NUMBER = L2B.checkin_number(4821)
const L2C_LECTURE = run_notebook(joinpath(WEEK02, "L2c", "CHEME-5820-L2c-Lecture-LinearDiscriminantAnalysis-Spring-2027.ipynb"))
const L2C_EXAMPLE = run_notebook(joinpath(WEEK02, "L2c", "CHEME-5820-L2c-Example-BanknoteLDA-Spring-2027.ipynb"))
const L2D_STUDENT = run_notebook(joinpath(WEEK02, "L2d", "CHEME-5820-L2d-Lab-LDAHeartFailure-Spring-2027.ipynb");
    substitutions = CHECKIN)
const L2D_SOLUTION = run_notebook(joinpath(WEEK02, "L2d", "CHEME-5820-L2d-Lab-LDAHeartFailureSolution-Spring-2027.ipynb");
    substitutions = CHECKIN)
const L2D_NUMBER = L2D_STUDENT.checkin_number(4821)

@testset "L2a spectral clustering example" begin
    eigenvalues = L2A_EXAMPLE.eigenvalues
    @test issorted(eigenvalues)
    @test abs(eigenvalues[1]) < 1e-8 # the normalized Laplacian has a zero eigenvalue
    gaps = zeros(9)
    for k ∈ 1:9
        gaps[k] = eigenvalues[k + 1] - eigenvalues[k]
    end
    @test L2A_EXAMPLE.number_of_clusters == argmax(gaps) # the largest gap among the first ten eigenvalues
    @test L2A_EXAMPLE.number_of_clusters == 5 # for the shipped width σ = 0.5
    @test sort(unique(L2A_EXAMPLE.spectral_assignments)) == collect(1:5) # no empty cluster
    @test length(L2A_EXAMPLE.kmeans_assignments) == 200
    @test isfile(joinpath(WEEK02, "L2a", "figs", "Fig-TwoRings-KMeans.png"))
end

@testset "L2b student functions (reference solution)" begin
    S = L2bSpectralClustering

    # two points one unit apart, with width 1 -
    @test S.gaussian_similarity([0.0 0.0; 1.0 0.0], 1.0) ≈ [0.0 exp(-0.5); exp(-0.5) 0.0]

    # four points on a line at 0, 1, 3, and 6: with k = 1, each point keeps only its nearest neighbor -
    W = S.gaussian_similarity(reshape([0.0, 1.0, 3.0, 6.0], 4, 1), 1.0)
    G = S.knn_graph(W, 1)
    expected = zeros(4, 4)
    for (i, j) ∈ [(1, 2), (2, 3), (3, 4)]
        expected[i, j] = W[i, j]
        expected[j, i] = W[j, i]
    end
    @test G == expected
    @test G == transpose(G)

    # two separate pairs of points: two zero eigenvalues, and one embedding row for each pair -
    B = [0.0 1.0 0.0 0.0; 1.0 0.0 0.0 0.0; 0.0 0.0 0.0 1.0; 0.0 0.0 1.0 0.0]
    L = S.normalized_laplacian(B)
    @test count(abs.(eigvals(Symmetric(L))) .< 1e-10) == 2
    U = S.spectral_embedding(L, 2)
    @test size(U) == (4, 2)
    @test U[1, :] ≈ U[2, :]
    @test U[3, :] ≈ U[4, :]
    @test abs(dot(U[1, :], U[3, :])) < 1e-10 # the two pairs get orthogonal rows
    @test_throws ArgumentError S.normalized_laplacian([0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]) # an isolated point

    # the supplied helper: agreement with the labels, up to swapping the two cluster names -
    @test S.agreement([1, 1, 2, 2], [2, 2, 1, 1]) == 1.0
    @test S.agreement([1, 2, 2, 2], [1, 1, 2, 2]) == 0.75
end

@testset "L2b ships stubs for the student functions" begin
    stub_path = joinpath(WEEK02, "L2b", "src", "Compute.jl")
    @test occursin("not implemented yet", read(stub_path, String))
    sandbox = Module(:L2bStubSandbox)
    Base.include(sandbox, stub_path)
    S = sandbox.L2bSpectralClustering
    W = [0.0 1.0; 1.0 0.0]
    @test_throws ErrorException S.gaussian_similarity([0.0 0.0; 1.0 0.0], 1.0)
    @test_throws ErrorException S.knn_graph(W, 1)
    @test_throws ErrorException S.normalized_laplacian(W)
    @test_throws ErrorException S.spectral_embedding(W, 1)
    @test S.agreement([1, 1, 2, 2], [2, 2, 1, 1]) == 1.0 # the supplied helper works in the student file
end

@testset "L2b spectral clustering separates the rings" begin
    rings = CSV.read(joinpath(WEEK02, "L2b", "data", "rings.csv"), DataFrame)
    moons = CSV.read(joinpath(WEEK02, "L2b", "data", "moons.csv"), DataFrame)
    @test size(rings) == (300, 3)
    @test size(moons) == (300, 3)
    X = Matrix{Float64}(rings[:, [:x1, :x2]])
    labels = Vector{Int64}(rings[:, :label])

    # spectral clustering with the lab's width and neighbor count matches the labels -
    Random.seed!(1234)
    spectral = L2bSpectralClustering.spectral_clustering(X, L2B.σ, L2B.number_of_neighbors, 2)
    @test L2bSpectralClustering.agreement(spectral, labels) == 1.0

    # K-means does not -
    Random.seed!(1234)
    kmeans = cluster_with_restarts(X, 2).assignments
    @test L2bSpectralClustering.agreement(kmeans, labels) < 0.75

    # the notebook's own results -
    @test L2B.agreement_table[1, :kmeans] < 0.75 # rings
    @test L2B.agreement_table[1, :spectral] == 1.0 # rings
    @test L2B.agreement_table[2, :kmeans] < 1.0 # moons
    @test L2B.agreement_table[2, :spectral] == 1.0 # moons
    @test L2B_NUMBER == round(rings[checkin_case(4821, 300), :x1]; digits = 3)
end

@testset "L2c banknote example" begin
    E = L2C_EXAMPLE
    @test length(E.y) == 1372
    @test E.S_b * E.w ≈ E.J .* (E.S_w * E.w) # the weights solve the generalized eigenvalue problem
    @test E.J ≈ maximum(E.λ) # Fisher's criterion is the largest generalized eigenvalue
    @test round(E.J, digits = 1) == 6.4 # the value the text cites
    @test count(E.ŷ .== E.y) == 1340 # the midpoint rule, on all 1,372 banknotes
    @test count((E.ŷ .== -1) .& (E.y .== 1)) == 0 # no forged banknote classified as genuine
    @test abs(E.w[4]) < 0.01 # the entropy gets a weight near zero
    @test round(100 * E.accuracy_pca) == 61 # the first principal component, as the text cites
    @test round(E.J_pca, digits = 2) == 0.16
    lo = minimum(E.z[E.y .== 1]) # the lowest LDA score of a forged banknote
    hi = maximum(E.z[E.y .== -1]) # the highest LDA score of a genuine banknote
    @test count((E.z .>= lo) .& (E.z .<= hi)) == 40 # banknotes in the overlap of the LDA histograms
    lo = minimum(E.z_pca[E.y .== 1])
    hi = maximum(E.z_pca[E.y .== -1])
    @test count((E.z_pca .>= lo) .& (E.z_pca .<= hi)) == 1140 # banknotes in the overlap of the PCA histograms
end

@testset "L2d LDA lab" begin
    for lab ∈ (L2D_STUDENT, L2D_SOLUTION)
        # the LDA direction attains the largest generalized eigenvalue, the maximum of Fisher's criterion -
        J = (lab.w' * lab.S_b * lab.w) / (lab.w' * lab.S_w * lab.w)
        @test J ≈ lab.λ̂ rtol = 1e-6
        @test lab.S_w ≈ transpose(lab.S_w)
        @test sum(lab.CM_lda) == 299 # every patient is classified once
        # the table of LDA weights lists every feature, largest weight first -
        @test nrow(lab.feature_weights) == 12
        @test issorted(abs.(lab.feature_weights[:, :weight]), rev = true)
    end
    @test L2D_STUDENT.CM_lda == L2D_SOLUTION.CM_lda
    @test L2D_NUMBER == round(MyHeartDiseaseClinicalDataset()[checkin_case(4821, 299), :platelets] / 1000; digits = 3)
end

@testset "week 2 names this course and term" begin
    files = String[joinpath(WEEK02, "README.md")]
    for (root, _, names) in walkdir(WEEK02)
        for name in names
            if endswith(name, ".ipynb") || endswith(name, ".jl")
                push!(files, joinpath(root, name))
            end
        end
    end
    @test length(files) >= 14
    for path in files
        text = read(path, String)
        @test !occursin("Spring 2026", text)
        @test !occursin("Spring-2026", text)
        @test !occursin("pwd()", text)
        @test !occursin("L3d", text) # the 2026 LDA derivation is now the L2c lecture
    end
end
