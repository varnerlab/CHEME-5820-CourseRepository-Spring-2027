# instructor/validation/week-06/runtests.jl
#
# Runs every week 6 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-06/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using DataFrames, JLD2, LinearAlgebra, Random, Statistics

const WEEK06 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-06"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables. The L6a and L6b
# notebooks seed the random number generator in their Include.jl files; the L6c and L6d notebooks do
# not, so the suite seeds it before running each of them -
const L6A_LECTURE = run_notebook_timed(joinpath(WEEK06, "L6a", "CHEME-5820-L6a-Lecture-ModernHopfieldNetworks-Spring-2027.ipynb"))
const L6A_EXAMPLE = run_notebook_timed(joinpath(WEEK06, "L6a", "CHEME-5820-L6a-Example-ModernHopfieldNetwork-Spring-2027.ipynb"))
const L6A_PROOF = run_notebook_timed(joinpath(WEEK06, "L6a", "CHEME-5820-L6a-Advanced-ConvergenceAttentionProof-Spring-2027.ipynb"))
const L6B_PATH = joinpath(WEEK06, "L6b", "CHEME-5820-L6b-Lab-HopfieldMarketGenerator-Spring-2027.ipynb")
const L6B = run_notebook_timed(L6B_PATH; substitutions = CHECKIN)
const L6B_METHOD = run_notebook_timed(joinpath(WEEK06, "L6b", "CHEME-5820-L6b-Advanced-GenerativeSamplerMethod-Spring-2027.ipynb"))
const L6B_EXAMPLE = run_notebook_timed(joinpath(WEEK06, "L6b", "CHEME-5820-L6b-Example-SyntheticMarketData-Spring-2027.ipynb"))
const L6C_LECTURE = run_notebook_timed(joinpath(WEEK06, "L6c", "CHEME-5820-L6c-Lecture-BoltzmannMachines-Spring-2027.ipynb"))
Random.seed!(1234)
const L6C_EXAMPLE = run_notebook_timed(joinpath(WEEK06, "L6c", "CHEME-5820-L6c-Example-SmallBoltzmannMachine-Spring-2027.ipynb"))
const L6C_TRAINING = run_notebook_timed(joinpath(WEEK06, "L6c", "CHEME-5820-L6c-Advanced-TrainingBoltzmannMachines-Spring-2027.ipynb"))
const L6D_PATH = joinpath(WEEK06, "L6d", "CHEME-5820-L6d-Lab-SmallBoltzmannMachine-Spring-2027.ipynb")
Random.seed!(1234)
const L6D = run_notebook_timed(L6D_PATH; substitutions = CHECKIN)

"""
    cosine_similarity(a, b) -> Float64

The cosine of the angle between the vectors `a` and `b`.
"""
function cosine_similarity(a::AbstractVector, b::AbstractVector)::Float64
    return dot(a, b) / (norm(a) * norm(b))
end

@testset "L6a example blends the stored faces at β = 0.01 and recovers the face at β = 100" begin
    model = L6A_EXAMPLE.model
    k = L6A_EXAMPLE.imageindextorecover
    @test length(L6A_EXAMPLE.training_image_dictionary) == 250

    # at the example's inverse temperature, β = 0.01, the state moves toward a blend of the stored
    # faces, which the example's Task 3 discusses -
    @test model.β == 0.01
    @test cosine_similarity(L6A_EXAMPLE.ŝᵢ, model.X̂[:, k]) < 0.99
    # the face that the example displays, the memory with the largest final probability, is not the
    # target face; the example's Task 3 opens with this failure -
    @test argmax(L6A_EXAMPLE.p[length(L6A_EXAMPLE.f) - 1]) != k

    # at a large inverse temperature, the same corrupted start recovers the stored face -
    sharp = deepcopy(model)
    sharp.β = 100.0
    ŝ, _, _ = recover(sharp, L6A_EXAMPLE.ŝₒ; maxiterations = 10000, ϵₚ = 1e-12, ϵₛ = 1e-12)
    @test cosine_similarity(ŝ, model.X̂[:, k]) > 0.99
end

@testset "L6b market generator lab" begin
    tickers = L6B.list_of_tickers
    @test size(L6B.G, 2) == length(tickers)

    # Task 4: one year of synthetic growth rates at each inverse temperature, one column per ticker -
    for β ∈ (13.0, 20.0)
        @test size(L6B.generated_growth_rates[β]) == (252, length(tickers))
        @test length(L6B.largest_weights[β]) == 252
    end
    j = findfirst(isequal("AAPL"), tickers)
    @test L6B.observed_std ≈ std(L6B.G[:, j])
    @test L6B.generated_std[20.0] ≈ std(L6B.generated_growth_rates[20.0][:, j])

    # at β = 20 each synthetic day copies one stored day; at β = 13 some days blend several stored
    # days, and the blend narrows the spread of the AAPL growth rates -
    @test mean(L6B.largest_weights[20.0]) > 0.99
    @test mean(L6B.largest_weights[13.0]) < mean(L6B.largest_weights[20.0])
    @test L6B.generated_std[13.0] < L6B.generated_std[20.0]

    # the example's synthetic path has one column per ticker -
    @test size(L6B_EXAMPLE.Ĝ, 2) == length(L6B_EXAMPLE.list_of_tickers)
end

@testset "L6b check-in number" begin
    market = load(joinpath(WEEK06, "data", "sp500-daily-vwap-2014-2024.jld2"))["dataset"]
    all_tickers = sort(collect(keys(market)))
    ticker = all_tickers[checkin_case(4821, length(all_tickers))]
    @test L6B.checkin_number(4821) == round(market[ticker][1, :volume_weighted_average_price]; digits = 2)
    @test_throws ArgumentError L6B.checkin_number(0)
end

"""
    largest_gap(workspace::Module) -> Float64

The largest difference between the exact Boltzmann probability `P[i]` and the sample frequency
`P̂[i]` over the states `i` of the notebook run `workspace`.
"""
function largest_gap(workspace::Module)::Float64
    gap = 0.0
    for i ∈ keys(workspace.P)
        gap = max(gap, abs(workspace.P[i] - workspace.P̂[i]))
    end
    return gap
end

@testset "L6c and L6d state frequencies match the Boltzmann probabilities" begin
    @test L6C_EXAMPLE.W == transpose(L6C_EXAMPLE.W)
    @test L6D.W == transpose(L6D.W)
    @test largest_gap(L6C_EXAMPLE) < 0.02
    @test largest_gap(L6D) < 0.02
end

@testset "L6d small Boltzmann machine lab" begin
    # the most frequent state in the samples is the lowest-energy state (the Check activity) -
    frequencies = [L6D.P̂[i] for i ∈ 0:7]
    @test argmax(frequencies) == argmin(L6D.energy_state_array)

    # training moves probability onto the two training patterns, [-1,-1,1] (state 1) and [1,1,-1] (state 6) -
    for i ∈ (1, 6)
        @test L6D.P_after[i] > L6D.P_before[i]
    end
    @test L6D.P_after[1] + L6D.P_after[6] > 0.5
end

@testset "L6d check-in number" begin
    # the lowest energy of the 3-node machine that the session code seeds, with the lab's own rule -
    Random.seed!(checkin_case(4821, 10000))
    W = 2 * randn(3, 3)
    b = randn(3)
    W = W - diagm(diag(W))
    W = (W + transpose(W)) / 2
    lowest = Inf
    for i ∈ 0:7
        s = 2 .* reverse(digits(i, base = 2, pad = 3)) .- 1
        lowest = min(lowest, -(1 / 2) * dot(s, W * s) - dot(b, s))
    end
    @test L6D.checkin_number(4821) == round(lowest; digits = 4)
    @test_throws ArgumentError L6D.checkin_number(0)
end

@testset "week 6 lab structure" begin
    for path ∈ (L6B_PATH, L6D_PATH)
        structure = lab_structure(path)
        @test structure.activities == 3
        @test structure.last_code_cell == CHECKIN_CELL
        @test structure.outputs == 0
    end
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK06))
end
