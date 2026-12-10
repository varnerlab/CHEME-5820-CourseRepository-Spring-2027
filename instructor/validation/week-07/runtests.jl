# instructor/validation/week-07/runtests.jl
#
# Runs every week 7 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-07/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using DataFrames, LinearAlgebra, NNlib, Random, Statistics

const WEEK07 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-07"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# The L7b lab plays two movies of 100 frames, with a pause after each frame; the suite turns them off -
const NO_MOVIES = ["do_I_want_to_see_a_movie = true" => "do_I_want_to_see_a_movie = false"]

# Run every notebook at the top level, before the test sets read its variables. The L7b lab seeds the
# random number generator in its Include.jl file; the suite seeds it before running each of the other
# notebooks that draw random numbers -
const L7A_LECTURE = run_notebook_timed(joinpath(WEEK07, "L7a", "CHEME-5820-L7a-Lecture-RestrictedBoltzmannMachines-Spring-2027.ipynb"))
Random.seed!(1234)
const L7A_EXAMPLE = run_notebook_timed(joinpath(WEEK07, "L7a", "CHEME-5820-L7a-Example-TrainingSmallBoltzmannMachine-Spring-2027.ipynb"))
const L7A_TRAINING = run_notebook_timed(joinpath(WEEK07, "L7a", "CHEME-5820-L7a-Advanced-TrainingBoltzmannMachines-Spring-2027.ipynb"))
const L7B_PATH = joinpath(WEEK07, "L7b", "CHEME-5820-L7b-Lab-RBMContrastiveDivergence-Spring-2027.ipynb")
const L7B = run_notebook_timed(L7B_PATH; substitutions = vcat(CHECKIN, NO_MOVIES))
const L7B_METHOD = run_notebook_timed(joinpath(WEEK07, "L7b", "CHEME-5820-L7b-Advanced-SamplingTrainingRBM-Spring-2027.ipynb"))
const L7C_LECTURE = run_notebook_timed(joinpath(WEEK07, "L7c", "CHEME-5820-L7c-Lecture-EnergyMethods-Spring-2027.ipynb"))
Random.seed!(1234)
const L7C_EXAMPLE = run_notebook_timed(joinpath(WEEK07, "L7c", "CHEME-5820-L7c-Example-StochasticAttentionDigits-Spring-2027.ipynb"))
Random.seed!(1234)
const L7C_JEM = run_notebook_timed(joinpath(WEEK07, "L7c", "CHEME-5820-L7c-Example-JointEnergyModelDigits-Spring-2027.ipynb"))
const L7C_LANDSCAPE = run_notebook_timed(joinpath(WEEK07, "L7c", "CHEME-5820-L7c-Advanced-EnergyLandscapeComparison-Spring-2027.ipynb"))
const L7C_LANGEVIN = run_notebook_timed(joinpath(WEEK07, "L7c", "CHEME-5820-L7c-Advanced-LangevinConvergence-Spring-2027.ipynb"))
const L7D_PATH = joinpath(WEEK07, "L7d", "CHEME-5820-L7d-Lab-StochasticAttention-Spring-2027.ipynb")
Random.seed!(1234)
const L7D = run_notebook_timed(L7D_PATH; substitutions = CHECKIN)

@testset "L7a example moves probability onto the training patterns" begin
    # states 1 and 6 are the training patterns [-1,-1,1] and [1,1,-1], in the example's numbering -
    before = L7A_EXAMPLE.P_before[1] + L7A_EXAMPLE.P_before[6]
    after = L7A_EXAMPLE.P_after[1] + L7A_EXAMPLE.P_after[6]
    @test after > before
    @test after > 0.5

    # states 1, 2, and 4 are the patterns p1, p2, and p3; X₂ holds p3 twice. The learned distribution follows the
    # pattern counts and does not collapse onto p3 -
    P₂ = L7A_EXAMPLE.P₂
    @test P₂[4] > P₂[1] + 0.1
    @test P₂[4] > P₂[2] + 0.1
    @test P₂[4] < 0.9

    # with weight decay, p3 keeps more probability than p1 and p2 -
    P_sampled = L7A_EXAMPLE.P_sampled
    @test P_sampled[4] > P_sampled[1]
    @test P_sampled[4] > P_sampled[2]
end

@testset "L7b lab loads its trained RBM and reconstructs corrupted test digits" begin
    @test size(L7B.newmodel.W) == (256, 1024)

    # the Task 3 reconstruction starts from the corrupted digit: the first column of the samples is the start -
    @test L7B.v̄[:, 1] == L7B.v̄ₒ

    table = L7B.reconstruction_table
    @test table.k == [1, 5, 25]

    # the trained RBM reconstructs the corrupted test digits with fewer wrong pixels than the untrained RBM -
    for i ∈ 1:nrow(table)
        @test table.trained_rbm[i] < table.untrained_rbm[i]
    end

    # more passes of block Gibbs sampling add wrong pixels to the trained RBM's reconstructions -
    @test table.trained_rbm[end] > table.trained_rbm[1]

    # the trained RBM copies its input: one pass changes few of the 256 pixels of a random pattern -
    @test L7B.random_pixels_changed < 0.1 * 256
end

@testset "L7b check-in number" begin
    usps = MyUSPSHandwrittenDigitImageDataset(joinpath(WEEK07, "data", "usps-digits.jld2"))
    record = usps.records[checkin_case(4821, 7291)]
    expected = 0
    for value ∈ record
        if value > 0
            expected += 1
        end
    end
    @test L7B.checkin_number(4821) == expected
    @test_throws ArgumentError L7B.checkin_number(0)
end

@testset "L7c example retrieves the corrupted memory" begin
    p = softmax(L7C_EXAMPLE.β_retrieval .* (transpose(L7C_EXAMPLE.X) * L7C_EXAMPLE.s_recovered))
    @test argmax(p) == L7C_EXAMPLE.memory_index
end

# The L7c class energy functions, loaded into their own module for the unit tests -
module L7cJEM
using VLDataScienceMachineLearningPackage
using LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-07", "L7c", "src", "JEM.jl"))
end

@testset "L7c class energy, gradient, and Langevin sampler" begin
    # a 2-class, 2-feature classifier with known parameters; the last column of W holds the biases -
    model = build(MySoftmaxRegressionClassificationModel, (number_of_features = 2, number_of_classes = 2,
        learning_rate = 0.1, λ = 0.0, maxiter = 1, batchsize = 1, seed = 1))
    model.W = [1.0 2.0 0.5; -1.0 0.0 0.25]
    x = [0.5, 1.0]
    λ = 0.2

    # E(x, y) = -z_y(x) + (λ/2)‖x‖², with z_1 = 3.0, z_2 = -0.25, and (λ/2)‖x‖² = 0.125 -
    @test L7cJEM.class_energy(x, 1, model, λ) ≈ -2.875
    @test L7cJEM.class_energy(x, 2, model, λ) ≈ 0.375

    # ∇E(x, y) = -W[y, 1:d] + λx -
    @test L7cJEM.class_energy_gradient(x, 1, model, λ) ≈ [-0.9, -1.8]
    @test L7cJEM.class_energy_gradient(x, 2, model, λ) ≈ [1.1, 0.2]

    # with a zero step size, the sampler returns its starting input -
    x₀ = [0.3, 0.7]
    @test L7cJEM.langevin_sample(1, model, λ, 100.0, 0.0, 50, x₀) == x₀

    # every pixel of a sample stays in the interval [0, 1] -
    s = L7cJEM.langevin_sample(1, model, λ, 1.0, 0.5, 50, x₀)
    @test all(0.0 .<= s .<= 1.0)
end

@testset "L7c example samples each digit from its class energy" begin
    # the classifier labels at least 9 of the 10 samples with the digit they were drawn for -
    @test count(L7C_JEM.sample_labels .== collect(1:10)) >= 9

    # each energy trace settles within the first 300 of the 500 steps -
    for y ∈ 1:10
        E = L7C_JEM.energy_trace[:, y]
        band = mean(E[401:500]) + 2 * std(E[401:500])
        @test findfirst(E .<= band) <= 300
    end

    # a larger inverse temperature gives more samples that the classifier labels correctly -
    table = L7C_JEM.temperature_table
    @test table.β == [1.0, 10.0, 100.0]
    @test table.correct_labels[1] < table.correct_labels[3]
    @test table.correct_labels[3] >= 9
end

@testset "L7d stochastic attention lab" begin
    # Task 1: at β_retrieval both methods retrieve the class of each corrupted digit -
    for r ∈ L7D.retrieval_results
        @test r.det_predicted == r.digit
        @test r.sto_predicted == r.digit
    end

    # the restored Task 3 parameters run the mixing study at four inverse temperatures -
    @test nrow(L7D.mixing_df) == 4

    table = L7D.generation_table
    @test table.β == [2.0, 10.0, 50.0]

    # every sample lies close to a stored digit, and a larger β gives samples closer to one -
    for i ∈ 1:nrow(table)
        @test table.mean_nearest_similarity[i] > 0.5
    end
    for i ∈ 2:nrow(table)
        @test table.mean_nearest_similarity[i] > table.mean_nearest_similarity[i - 1]
    end

    # the noise term spreads the samples over more stored memories than the deterministic update reaches -
    for i ∈ 1:nrow(table)
        @test table.distinct_memories_stochastic[i] > table.distinct_memories_deterministic[i]
    end
end

@testset "L7d check-in number" begin
    images = MyMNISTHandwrittenDigitImageDataset(joinpath(WEEK07, "data", "mnist-digits-1000.jld2");
        number_of_examples = 1000)
    image = images[3][:, :, checkin_case(4821, 1000)]
    total = 0.0
    for value ∈ image
        total += Float64(value)
    end
    @test L7D.checkin_number(4821) == round(total / length(image); digits = 4)
    @test_throws ArgumentError L7D.checkin_number(0)
end

@testset "week 7 lab structure" begin
    for path ∈ (L7B_PATH, L7D_PATH)
        structure = lab_structure(path)
        @test structure.activities == 3
        @test structure.last_code_cell == CHECKIN_CELL
        @test structure.outputs == 0
    end
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK07))
end
