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

@testset "week 8 lab structure" begin
    s = lab_structure(L8B_PATH)
    @test s.activities == 3
    @test s.last_code_cell == CHECKIN_CELL
    @test s.outputs == 0
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK08))
end
