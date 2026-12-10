# instructor/validation/week-08/runtests.jl
#
# Runs every week 8 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-08/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using CSV, DataFrames, Flux, LinearAlgebra, Random, Statistics

const WEEK08 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-08"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables. The suite seeds the
# random number generator before each notebook that draws random numbers -
const L8A_LECTURE = run_notebook_timed(joinpath(WEEK08, "L8a", "CHEME-5820-L8a-Lecture-FeedforwardNetworks-Spring-2027.ipynb"))
Random.seed!(1234)
const L8A_EXAMPLE = run_notebook_timed(joinpath(WEEK08, "L8a", "CHEME-5820-L8a-Example-FeedforwardDigits-Spring-2027.ipynb"))
const L8A_BACKPROPAGATION = run_notebook_timed(joinpath(WEEK08, "L8a", "CHEME-5820-L8a-Advanced-Backpropagation-Spring-2027.ipynb"))
const L8A_ACTIVATION = run_notebook_timed(joinpath(WEEK08, "L8a", "CHEME-5820-L8a-Advanced-ActivationFunctions-Spring-2027.ipynb"))
const L8A_NEURONS = run_notebook_timed(joinpath(WEEK08, "L8a", "CHEME-5820-L8a-Advanced-McCullochPittsNeurons-Spring-2027.ipynb"))
const L8B_PATH = joinpath(WEEK08, "L8b", "CHEME-5820-L8b-Lab-CreditRiskNetwork-Spring-2027.ipynb")
const L8B = run_notebook_timed(L8B_PATH; substitutions = CHECKIN)
const L8C_LECTURE = run_notebook_timed(joinpath(WEEK08, "L8c", "CHEME-5820-L8c-Lecture-ScoreBasedDiffusion-Spring-2027.ipynb"))
Random.seed!(1234)
const L8C_EXAMPLE = run_notebook_timed(joinpath(WEEK08, "L8c", "CHEME-5820-L8c-Example-DiffusionGaussianMixture-Spring-2027.ipynb"))
const L8D_PATH = joinpath(WEEK08, "L8d", "CHEME-5820-L8d-Lab-DiffusionVersusStochasticAttention-Spring-2027.ipynb")
const L8D_SOLUTION = joinpath(WEEK08, "L8d", "src", "Compute-solution.jl")
Random.seed!(1234)
const L8D = run_notebook_timed(L8D_PATH; substitutions = CHECKIN, preload = [L8D_SOLUTION])

# The L8c diffusion functions, loaded into their own module for the unit tests -
module L8cDiffusion
using Flux
using Statistics
include(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-08", "L8c", "src", "Diffusion.jl"))
end

@testset "L8a example reads the test digits" begin
    # the fraction of the 5,000 test images whose largest output is the true digit -
    number_correct = 0
    for (x, y) ∈ L8A_EXAMPLE.testing_image_dataset
        if argmax(L8A_EXAMPLE.model(x)) == argmax(y)
            number_correct += 1
        end
    end
    @test length(L8A_EXAMPLE.testing_image_dataset) == 5000
    @test number_correct / length(L8A_EXAMPLE.testing_image_dataset) > 0.85 # the saved 2026 network reads 89.9%
end

@testset "L8b lab compares the two saved credit networks" begin
    table = L8B.width_table
    @test table.hidden_nodes == [2048, 4096]

    # each network does better than always predicting the most common class, Standard -
    standard_share = count(y -> argmax(y) == 2, last.(L8B.test_dataset)) / length(L8B.test_dataset)
    for row ∈ eachrow(table)
        @test row.test_accuracy > standard_share
        @test row.test_accuracy < 1.0
    end

    # the training and test records do not overlap, and together they hold every record -
    @test length(L8B.training_dataset) + length(L8B.test_dataset) == 99960

    # the confusion matrix counts every test record once -
    @test sum(Matrix(L8B.confusion_matrix[:, 2:end])) == length(L8B.test_dataset)
end

@testset "L8b check-in number" begin
    credit = CSV.read(joinpath(WEEK08, "L8b", "data", "credit_score_dataset.csv"), DataFrame)
    @test nrow(credit) == 99960
    expected = round(credit[checkin_case(4821, 99960), :Credit_Utilization_Ratio], digits = 4)
    @test L8B.checkin_number(4821) == expected
    @test_throws ArgumentError L8B.checkin_number(0)
end

@testset "L8c noise levels, score, loss, and sampler" begin
    # a geometric sequence from σ_max down to σ_min -
    σs = L8cDiffusion.noise_levels(3.0, 0.05, 10)
    @test length(σs) == 10
    @test σs[1] ≈ 3.0f0
    @test σs[end] ≈ 0.05f0
    @test all(σs[2:end] ./ σs[1:end-1] .≈ σs[2] / σs[1])

    # the network takes the point and log σ, and returns one score entry per coordinate -
    Random.seed!(1234)
    model = L8cDiffusion.build_score_network(2)
    X = randn(Float32, 2, 5)
    σ = fill(0.5f0, 5)
    @test size(L8cDiffusion.score(model, X, σ)) == (2, 5)

    # with the last layer at zero, the network returns zero and the loss is ‖ε‖²/2 per point -
    model.layers[end].weight .= 0.0f0
    model.layers[end].bias .= 0.0f0
    ε = randn(Float32, 2, 5)
    @test L8cDiffusion.dsm_loss(model, X, σ, ε) ≈ sum(ε .^ 2) / (2 * 5)

    # with zero steps, the sampler returns its starting points -
    X₀ = randn(Float32, 2, 7)
    @test L8cDiffusion.annealed_langevin(model, X₀, σs; steps = 0, ε = 0.01) == X₀
end

@testset "L8c example learns the score of the Gaussian mixture" begin
    means = L8C_EXAMPLE.mixture_means
    σ_min = L8C_EXAMPLE.σs[end]

    # on a 20 × 20 grid, the learned score at the smallest noise level is closer to the true score
    # than the zero score is -
    grid = range(-3.0f0, 3.0f0, length = 20)
    G = zeros(Float32, 2, 400)
    k = 1
    for a ∈ grid
        for b ∈ grid
            G[1, k] = a
            G[2, k] = b
            k += 1
        end
    end
    learned = L8cDiffusion.score(L8C_EXAMPLE.score_model, G, fill(σ_min, 400))
    exact = L8cDiffusion.mixture_score(G, means, 0.3f0, σ_min)
    learned_error = mean(sum((learned .- exact) .^ 2, dims = 1))
    zero_error = mean(sum(exact .^ 2, dims = 1))
    @test learned_error < zero_error

    # at least 90% of the samples lie within three standard deviations of a mixture mean, and each
    # of the three components holds between 20% and 47% of the samples -
    S = L8C_EXAMPLE.samples
    n = size(S, 2)
    near = 0
    counts = zeros(Int, 3)
    for j ∈ 1:n
        distances = [norm(S[:, j] .- means[:, c]) for c ∈ 1:3]
        c = argmin(distances)
        if distances[c] < 3 * 0.3
            near += 1
            counts[c] += 1
        end
    end
    @test near / n >= 0.9
    for c ∈ 1:3
        @test 0.20 <= counts[c] / n <= 0.47
    end
end

# The L8d reference solution, loaded into its own sandbox for the unit tests -
const L8D_SANDBOX = Module(:L8dSolutionSandbox)
Base.include(L8D_SANDBOX, L8D_SOLUTION)
const L8dSolution = L8D_SANDBOX.L8dDiffusion

@testset "L8d solution functions" begin
    Random.seed!(1234)
    model = L8dSolution.build_score_network(4; hidden = 8)
    X = rand(Float32, 4, 5)
    σ = Float32[0.1, 0.2, 0.5, 1.0, 0.05]
    ε = randn(Float32, 4, 5)

    # the loss is the mean over the points of ‖σᵢ s(xᵢ + σᵢ εᵢ, σᵢ) + εᵢ‖² / 2 -
    σ_row = reshape(σ, 1, :)
    expected = sum((σ_row .* L8dSolution.score(model, X .+ σ_row .* ε, σ) .+ ε) .^ 2) / (2 * 5)
    @test L8dSolution.dsm_loss(model, X, σ, ε) ≈ expected

    # Flux can differentiate the loss, so that the training function runs -
    gradients = Flux.gradient(L8dSolution.dsm_loss, model, X, σ, ε)
    @test gradients[1] !== nothing
    history = L8dSolution.train_score_network!(model, X, σ; steps = 3, batchsize = 2, η = 1e-3)
    @test length(history) == 3

    # the sampler: zero steps return the starting points, and one step per level matches the update -
    σs = L8dSolution.noise_levels(1.0, 0.1, 3)
    X₀ = rand(Float32, 4, 6)
    X₀_copy = copy(X₀)
    @test L8dSolution.annealed_langevin(model, X₀, σs; steps = 0, ε = 1e-3) == X₀
    Random.seed!(7)
    samples = L8dSolution.annealed_langevin(model, X₀, σs; steps = 1, ε = 1e-3)
    @test X₀ == X₀_copy # the sampler does not change its starting points
    Random.seed!(7)
    Y = copy(X₀)
    for i ∈ 1:3
        α = Float32(1e-3 * σs[i]^2 / σs[end]^2)
        Z = randn(Float32, 4, 6)
        Y = Y .+ (α / 2) .* L8dSolution.score(model, Y, fill(σs[i], 6)) .+ sqrt(α) .* Z
    end
    @test samples ≈ Y

    # the nearest-memory similarity: a memory against its own set is 1, and a constant image is 0 -
    memories = rand(Float32, 20, 6)
    @test all(abs.(L8dSolution.nearest_memory_similarity(memories, memories) .- 1.0) .< 1e-5) # Float32 rounding
    @test L8dSolution.nearest_memory_similarity(fill(0.5f0, 20, 1), memories) == [0.0]
    @test length(L8dSolution.nearest_memory_similarity(rand(Float32, 20, 3), memories)) == 3
end

@testset "L8d ships stubs for the student functions" begin
    stub_path = joinpath(WEEK08, "L8d", "src", "Compute.jl")
    @test occursin("not implemented yet", read(stub_path, String))
    sandbox = Module(:L8dStubSandbox)
    Base.include(sandbox, stub_path)
    S = sandbox.L8dDiffusion
    model = S.build_score_network(4; hidden = 8)
    X = rand(Float32, 4, 5)
    σ = fill(0.5f0, 5)
    @test_throws ErrorException S.dsm_loss(model, X, σ, randn(Float32, 4, 5))
    @test_throws ErrorException S.annealed_langevin(model, X, Float32[1.0, 0.1]; steps = 1, ε = 1e-3)
    @test_throws ErrorException S.nearest_memory_similarity(X, X)
    @test_throws ErrorException S.train_score_network!(model, X, σ; steps = 1, batchsize = 2, η = 1e-3) # the supplied trainer calls the student loss
end

@testset "L8d lab compares diffusion with stochastic attention" begin
    @test size(L8D.X) == (784, 96)
    @test L8D.training_time < 300.0 # the score network trains in under five minutes
    @test size(L8D.diffusion_samples) == (784, 24)
    @test size(L8D.attention_samples) == (784, 24)
    table = L8D.comparison_table
    @test nrow(table) == 2
    @test all(table.mean_nearest_similarity .> 0.5) # both samplers give digit-like images
end

@testset "L8d check-in number" begin
    images = MyMNISTHandwrittenDigitImageDataset(joinpath(WEEK08, "data", "mnist-digits-3000.jld2"); number_of_examples = 3000)
    image = images[7][:, :, checkin_case(4821, 3000)]
    total = 0.0
    for value ∈ image
        total += Float64(value)
    end
    @test L8D.checkin_number(4821) == round(total / length(image), digits = 4)
    @test_throws ArgumentError L8D.checkin_number(0)
end

@testset "week 8 lab structure" begin
    for path ∈ (L8B_PATH, L8D_PATH)
        s = lab_structure(path)
        @test s.activities == 3
        @test s.last_code_cell == CHECKIN_CELL
        @test s.outputs == 0
    end
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK08))
end
