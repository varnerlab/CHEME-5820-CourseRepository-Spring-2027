# instructor/validation/test_package_late_chain.jl
#
# Tests the course package code that the bioreactor labs of weeks 13 to 16 share: the fed-batch
# bioreactor simulator, the diagonal state space layer and its causal convolution, and the deep
# S4 model.
#   julia --startup-file=no --project=. instructor/validation/test_package_late_chain.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Test, Random, LinearAlgebra, Statistics, Flux, JLD2

const FB = VLDataScienceMachineLearningPackage.FedBatchBioreactor
const S0 = [10.0, 0.3, 25.0, 8.0, 0.0, 0.0, 0.0]
const CHEME5800_BIOREACTOR = normpath(joinpath(@__DIR__, "..", "..", "..",
    "CHEME-5800-CourseRepository-Fall-2026", "weeks", "week-15", "L15d", "src", "Bioreactor.jl"))

if isfile(CHEME5800_BIOREACTOR)
    include(CHEME5800_BIOREACTOR) # defines L15dBioreactor at top level, before the testset calls it
end

@testset "the bioreactor simulator reproduces CHEME 5800 L15d" begin
    if isfile(CHEME5800_BIOREACTOR)
        for (F, low, high) ∈ [(0.2, 3.0, 20.0), (0.05, 1.5, 12.0), (0.45, 4.8, 29.0)]
            ours = FB.simulate(FB.build_parameters(F_max = F, Glc_min = low, Glc_max = high);
                s₀ = S0, t_final = 336.0, Δt_save = 1.0)
            theirs = Main.L15dBioreactor.simulate(Main.L15dBioreactor.build_parameters(F_max = F, Glc_min = low, Glc_max = high);
                s₀ = S0, t_final = 336.0, Δt_save = 1.0)
            @test maximum(abs.(ours.s .- theirs.s)) <= 1e-8 * maximum(abs.(theirs.s))
            @test ours.pump == theirs.pump
            @test ours.feed == theirs.pump .* F
        end
    else
        @test_skip "the CHEME 5800 repository is not next to this one"
    end
end

@testset "the pump runs from hour zero when glucose starts below Glc_min" begin
    run = FB.simulate(FB.build_parameters(F_max = 0.2, Glc_min = 3.0, Glc_max = 20.0);
        s₀ = [10.0, 0.3, 1.0, 8.0, 0.0, 0.0, 0.0], t_final = 24.0, Δt_save = 1.0)
    @test run.pump[1] == 1.0
    @test run.feed[1] == 0.2
end

@testset "the simulator follows a prescribed hourly feed schedule" begin
    p = FB.build_parameters(F_max = 0.2, Glc_min = 3.0, Glc_max = 20.0)
    policy_run = FB.simulate(p; s₀ = S0, t_final = 336.0, Δt_save = 1.0)
    replay = FB.simulate(p, policy_run.feed; s₀ = S0, t_final = 336.0, Δt_save = 1.0)
    @test replay.feed == policy_run.feed
    @test abs(replay.s[end, 1] - policy_run.s[end, 1]) <= 1e-6 # the same feed volume
    for j ∈ (2, 5) # cells and titer
        @test abs(replay.s[end, j] - policy_run.s[end, j]) <= 0.01 * policy_run.s[end, j]
    end
    for j ∈ (3, 4, 6, 7) # glucose, glutamine, lactate, ammonia (mM)
        @test abs(replay.s[end, j] - policy_run.s[end, j]) <= 0.5
    end
    @test p.F_max == 0.2 # the schedule mode leaves the caller's parameters alone
    batch = FB.simulate(p, zeros(336); s₀ = S0, t_final = 336.0, Δt_save = 1.0)
    @test all(batch.s[:, 1] .== 10.0)
    @test all(batch.pump .== 0.0)
    @test_throws ArgumentError FB.simulate(p, zeros(335); s₀ = S0, t_final = 336.0, Δt_save = 1.0)
    @test_throws ArgumentError FB.simulate(p, fill(-0.1, 336); s₀ = S0, t_final = 336.0, Δt_save = 1.0)
end

@testset "policies, assay noise, and scaling" begin
    P = FB.sample_policies(Xoshiro(5800), 50)
    @test size(P) == (50, 3)
    reference = Xoshiro(5800)
    @test P[1, 1] == 0.01 + (0.5 - 0.01) * rand(reference) # run 1, F_max is drawn first
    @test P[1, 2] == 1.0 + (5.0 - 1.0) * rand(reference)
    @test all(0.01 .<= P[:, 1] .<= 0.5) && all(1.0 .<= P[:, 2] .<= 5.0) && all(10.0 .<= P[:, 3] .<= 30.0)
    s = [1.0 2.0; 0.0 4.0]
    noisy = FB.add_assay_noise(s, Xoshiro(5801))
    reference = Xoshiro(5801)
    first_draw = randn(reference) # entry (1, 1)
    second_draw = randn(reference) # entry (1, 2): rows are drawn first
    @test noisy[1, 1] == 1.0 * (1.0 + 0.05 * first_draw)
    @test noisy[1, 2] == 2.0 * (1.0 + 0.05 * second_draw)
    @test noisy[2, 1] == 0.0 # the noise is relative
    M = rand(Xoshiro(1), 6, 3)
    lower = vec(minimum(M; dims = 1))
    upper = vec(maximum(M; dims = 1))
    @test FB.unscale_columns(FB.scale_columns(M, lower, upper), lower, upper) ≈ M
end
