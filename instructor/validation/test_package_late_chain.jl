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
    bad = zeros(336); bad[101] = NaN # a schedule with a missing feed rate
    @test_throws ArgumentError FB.simulate(p, bad; s₀ = S0, t_final = 336.0, Δt_save = 1.0)
    bad[101] = Inf # a schedule with an infinite feed rate
    @test_throws ArgumentError FB.simulate(p, bad; s₀ = S0, t_final = 336.0, Δt_save = 1.0)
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

# the causal convolution as a double loop, the reference for the fast version -
function direct_convolution(K, U)
    (C, L, B) = size(U)
    Y = zeros(eltype(U), C, L, B)
    for c ∈ 1:C, b ∈ 1:B, k ∈ 1:L, j ∈ 1:k
        Y[c, k, b] += K[k - j + 1, c] * U[c, j, b]
    end
    return Y
end

# the gradients of sum(Y .* dY) with respect to K and U, as double loops -
function direct_gradients(K, U, dY)
    (C, L, B) = size(U)
    dK = zeros(size(K))
    dU = zeros(size(U))
    for c ∈ 1:C, b ∈ 1:B, k ∈ 1:L, j ∈ 1:k
        dK[k - j + 1, c] += dY[c, k, b] * U[c, j, b]
        dU[c, j, b] += K[k - j + 1, c] * dY[c, k, b]
    end
    return dK, dU
end

weighted_sum(K, U, dY) = sum(causal_convolution(K, U) .* dY)

@testset "the normal part of LegS has eigenvalues with real part -1/2" begin
    (Λ, b) = legs_normal_modes(8)
    @test length(Λ) == 8 && length(b) == 8
    @test all(abs.(real.(Λ) .+ 0.5) .<= 1e-8)
    @test all(imag.(Λ) .> 0)
end

@testset "the causal convolution matches a direct sum, and so do its gradients" begin
    rng = Xoshiro(7)
    for (C, L, B) ∈ [(3, 20, 4), (2, 1, 1), (4, 9, 1)]
        K = randn(rng, L, C)
        U = randn(rng, C, L, B)
        dY = randn(rng, C, L, B)
        @test maximum(abs.(causal_convolution(K, U) .- direct_convolution(K, U))) <= 1e-12
        (gK, gU, _) = Flux.gradient(weighted_sum, K, U, dY)
        (rK, rU) = direct_gradients(K, U, dY)
        @test maximum(abs.(gK .- rK)) <= 1e-10 && maximum(abs.(gU .- rU)) <= 1e-10
    end
    @test_throws DimensionMismatch causal_convolution(randn(5, 3), randn(3, 6, 2))
end

@testset "the layer's convolution equals its recurrence, and every mode is stable" begin
    layer = build(MyDiagonalStateSpaceLayer, (channels = 3, modes = 4, Δ_min = 0.01, Δ_max = 1.0, rng = Xoshiro(3), precision = Float64))
    U = randn(Xoshiro(4), 3, 50, 1)
    @test maximum(abs.(layer(U)[:, :, 1] .- run_recurrence(layer, U[:, :, 1]))) <= 1e-10
    (Kre, Kim) = state_kernels(layer, 50)
    K = convolution_kernel(layer, 50)
    for c ∈ 1:3
        columns = ((c - 1) * 4 + 1):(c * 4)
        @test K[:, c] ≈ Kre[:, columns] * layer.Cr[:, c] .- Kim[:, columns] * layer.Ci[:, c]
    end
    @test all(0.01 - 1e-12 .<= exp.(layer.logΔ) .<= 1.0 + 1e-12)
    wild = build(MyDiagonalStateSpaceLayer, (channels = 8, modes = 4, Δ_min = 1e-4, Δ_max = 10.0, rng = Xoshiro(5), precision = Float64))
    wild.a .= 3 .* randn(Xoshiro(6), 4, 8)
    @test all(abs.(discretize(wild)[1]) .< 1)
    small = build(MyDiagonalStateSpaceLayer, (channels = 3, modes = 4, Δ_min = 0.01, Δ_max = 1.0, rng = Xoshiro(3), precision = Float32))
    @test eltype(small(Float32.(U))) == Float32
end

delay_loss(model, U, Y) = Flux.mse(model(U), Y)

@testset "the deep S4 model's convolution equals its recurrence" begin
    model = build(MyDeepStateSpaceModel, (inputs = 2, outputs = 3, width = 6, modes = 4, layers = 2, Δ_min = 0.01, Δ_max = 1.0, rng = Xoshiro(11), precision = Float64))
    U = randn(Xoshiro(12), 2, 40, 1)
    @test maximum(abs.(model(U)[:, :, 1] .- run_recurrence(model, U[:, :, 1]))) <= 1e-10
end

@testset "the deep S4 model learns a five-step delay" begin
    model = build(MyDeepStateSpaceModel, (inputs = 1, outputs = 1, width = 8, modes = 4, layers = 1, Δ_min = 0.01, Δ_max = 1.0, rng = Xoshiro(13), precision = Float32))
    U = randn(Xoshiro(14), Float32, 1, 64, 16)
    Y = zeros(Float32, 1, 64, 16)
    Y[:, 6:end, :] .= U[:, 1:(end - 5), :]
    start = delay_loss(model, U, Y)
    state = Flux.setup(Adam(1f-2), model)
    for iteration ∈ 1:300
        (_, gradients) = Flux.withgradient(delay_loss, model, U, Y)
        Flux.update!(state, model, gradients[1])
    end
    @test delay_loss(model, U, Y) < 0.1 * start
    @test eltype(model(U)) == Float32
end

@testset "a deep S4 checkpoint loads only into a model of the same shape" begin
    settings = (inputs = 2, outputs = 3, width = 6, modes = 4, layers = 2, Δ_min = 0.01, Δ_max = 1.0, precision = Float32)
    model = build(MyDeepStateSpaceModel, merge(settings, (rng = Xoshiro(15),)))
    path = joinpath(mktempdir(), "model.jld2")
    JLD2.save(path, "model_state", Flux.state(model))
    copy_model = build(MyDeepStateSpaceModel, merge(settings, (rng = Xoshiro(16),)))
    Flux.loadmodel!(copy_model, JLD2.load(path, "model_state"))
    U = randn(Xoshiro(17), Float32, 2, 30, 2)
    @test copy_model(U) == model(U)
    wider = build(MyDeepStateSpaceModel, merge(settings, (width = 8, rng = Xoshiro(18))))
    @test_throws Exception Flux.loadmodel!(wider, JLD2.load(path, "model_state"))
end
