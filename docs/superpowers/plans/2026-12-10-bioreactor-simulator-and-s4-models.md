# Bioreactor Simulator and S4 Models Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the working code that the week 13 meetings L13c and L13d need: the shared fed-batch
bioreactor simulator in the course package, the four bioreactor emulators of the L13d lab with
reference checkpoints that each train in under about five minutes, and the deep S4 language model
of the L13c example, trained ahead of time.

**Architecture:** The simulator and the S4 building blocks go in the vendored course package
(`code/src`), because the L13d, L14d, L15d, and L16b labs all use them (spec Section 6.1). The code
that only L13d or L13c uses goes in that meeting's `src/` folder. Instructor scripts in
`instructor/models/` train the models and write the checkpoints into each meeting's `data/` folder.
This plan writes no notebook. A later plan writes the L13c and L13d notebooks on top of this code,
and decides which functions students write in `src/Compute.jl`.

**Tech Stack:** Julia 1.12.7 and the root environment: Flux 0.16.12 (Zygote 0.7.22, Optimisers
0.4.13, Functors 0.5.5), ChainRulesCore 1.26.10, OrdinaryDiffEqTsit5 2.1.6, JLD2.

**Spec:** `docs/superpowers/specs/2026-12-09-spring-2027-course-design.md`: Sections 6.1 and 6.2,
Section 8 (stream 2), and the first call of Section 9 (the prescribed feed schedule).

**Sources:**
- The CHEME 5800 simulator: `../CHEME-5800-CourseRepository-Fall-2026/weeks/week-15/L15d/src/Bioreactor.jl`,
  and `scale_columns(...)` and `unscale_columns(...)` in `Utility.jl` of the same folder.
- The throwaway test of 2026-12-09: `/private/tmp/claude-502/s/982489176288/scratchpad/s4spike/`
  (`data_baseline.jl`, `emulator.jl`, and the `emu_*.txt` logs). It is scratch and may vanish.
  Every setting and number this plan needs from it is copied here.
- NanoGPT: `weeks/week-13/L13b/src/` and `weeks/week-13/L13b/data/nanogpt_d64_h8_l4_c128.jld2`
  (215,552 parameters; `D_MODEL = 64`, `N_HEADS = 8`, `N_LAYERS = 4`, `CTX_LEN = 128`,
  `D_FF = 256`, `BATCHSIZE = 32`, 20 epochs of 500 iterations, Adam `3f-3`, seed 42).

## Global Constraints

- One root environment. Add no package that is not already in `Manifest.toml`. The course package
  gains two dependencies that are already there: `OrdinaryDiffEqTsit5` and `ChainRulesCore`.
- Trainable types are plain structs with the default positional constructor and no inner
  constructor, so that Functors 0.5 can rebuild them in `Flux.update!`. This differs from the
  package's empty-constructor style, which Optimisers cannot rebuild.
- Neural-network arrays use the Flux layout `(channels, time, batch)`, as the L13b NanoGPT does.
  The package's LegS code keeps its own layout (one row per time step); convert at the boundary.
- Trainable models and their data are Float32. The simulator, the run file, and the ridge fit
  are Float64.
- Checkpoints are saved as `JLD2.save(path, "model_state", Flux.state(model), ...)` and loaded
  with `Flux.loadmodel!`, as the L13b NanoGPT does. Never save a struct type into a JLD2 file.
- Training budget. The spec's anti-goal: no lab model takes more than about five minutes to
  train, and no lab more than about fifteen minutes in all. On this machine (Apple M3 Ultra),
  in a fresh process with one Julia thread and `BLAS.set_num_threads(4)`, each trained L13d model
  takes at most 120 s, compile time included, and the three together at most 360 s. The factor
  of two covers a student laptop that runs half as fast.
- Seeds. The runs use seed 5800 (the policies and the split) and seed 5801 (the noise), the seeds
  of CHEME 5800 L15d. The L13d runs therefore equal the CHEME 5800 runs, and the spec's evidence
  table carries over. Every training run uses seed 1, except the language model, which uses 42 as
  NanoGPT does.
- Simulator settings, copied from CHEME 5800 L15d: `s₀ = [10.0, 0.3, 25.0, 8.0, 0.0, 0.0, 0.0]`,
  `t_final = 336.0` h, `Δt_save = 1.0` h, 5% relative assay noise, and the policy ranges
  `F_max ∈ (0.01, 0.5)` L/h, `Glc_min ∈ (1.0, 5.0)` mM, and `Glc_max ∈ (10.0, 30.0)` mM. There
  are 50 runs: 40 training runs and 10 test runs.
- Code style for every file under `code/src` and `weeks/`: course-style Julia. Every top-level
  function has a docstring with `### Arguments` and `### Returns`, and every step has a comment.
  Use explicit loops and if-blocks. Do not use closures, `do` blocks, ternary chains, or
  `x || throw` one-liners. A gradient is `Flux.withgradient(loss, model, inputs, targets)` with a
  named loss function, never a closure.
- Writing voice in docstrings and comments: never start a sentence with a backticked name, and
  use no coined labels.
- No file under `code/src` contains "Spring 2026" or "Fall 2026" (a package test checks this).
  Cite "CHEME 5800 L15d", without the term.
- This plan changes no notebook, README, or `release.toml`. The week 13 README keeps L13c and L13d
  as "Posted later in the term". The new folders `weeks/week-13/L13c/` and `weeks/week-13/L13d/`
  hold only `src/` and `data/`. The `release.toml` file does not list them, so no bundle ships them.
- Commit on local `main`, and never push or tag. Every commit message ends with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A feed schedule with the wrong length or a negative entry. Expected: the simulator throws an
   `ArgumentError` that names the problem (Task 1 test).
2. Glucose that starts below `Glc_min`. Expected: the pump runs from hour zero, as in CHEME 5800
   (Task 1 test).
3. A convolution of one sequence (batch 1) or of one time step, and a kernel that does not match
   the sequence. Expected: the correct output, or a `DimensionMismatch` (Task 2 test).
4. A checkpoint loaded into a model of another width or another number of modes. Expected:
   `Flux.loadmodel!` throws an error (Task 3 test).
5. Float64 data given to a Float32 model. Expected: the forecasts come back Float32, and training
   converts the data once (Task 5 test).

## Commands

- Package tests: `julia --startup-file=no --project=. instructor/validation/test_package_late_chain.jl`
- Week 13 model tests: `julia --startup-file=no --project=. instructor/validation/test_week_13_models.jl`
- The existing checks every task must keep green:
  `julia --startup-file=no --project=. instructor/validation/test_package_weeks_01_04.jl`,
  `julia --startup-file=no --project=. instructor/validation/test_package_weeks_05_15.jl`, and
  `julia --startup-file=no --project=. instructor/validation/week-13/runtests.jl`.

---

### Task 1: The fed-batch bioreactor simulator in the course package

**Files:**
- Create: `code/src/FedBatchBioreactor.jl` (module `FedBatchBioreactor`, a submodule like `HockinMannModel`)
- Modify: `code/src/VLDataScienceMachineLearningPackage.jl` (include the file after the
  `HockinMannModel` line, and add `export FedBatchBioreactor;` next to `export HockinMannModel;`)
- Modify: `code/Project.toml` (`OrdinaryDiffEqTsit5 = "2.1"`, plus the module that defines
  `ContinuousCallback` and `CallbackSet` if `OrdinaryDiffEqTsit5` does not re-export them;
  that module is already in the Manifest), then run `Pkg.resolve()` on the root environment
- Modify: `docs/src/library.md` (a section for the submodule, written like the Hockin–Mann section)
- Test: create `instructor/validation/test_package_late_chain.jl`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces (a notebook calls each name with the module in front, such as
  `FedBatchBioreactor.simulate(...)`, because the package has its own `simulate` and `build`):
  - `MyFedBatchParameters` and `build_parameters(; F_max::Float64, Glc_min::Float64, Glc_max::Float64)::MyFedBatchParameters`,
    with the CHEME 5800 constants unchanged.
  - `simulate(p::MyFedBatchParameters; s₀::Vector{Float64}, t_final::Float64, Δt_save::Float64)::NamedTuple`
    returns `(t, s, pump, feed)`. This is the CHEME 5800 policy mode. The new `feed` field equals
    `pump .* p.F_max`, the mean feed rate (L/h) of each interval.
  - `simulate(p::MyFedBatchParameters, feed_schedule::Vector{Float64}; s₀, t_final, Δt_save)::NamedTuple`
    returns `(t, s, pump, feed)`. This is the schedule mode: the feed rate is `feed_schedule[k]`
    (L/h) for all of the interval `[t[k], t[k+1]]`, and the policy numbers in `p` are not used.
    The result has `feed == feed_schedule`, and `pump[k]` is `1.0` when `feed_schedule[k] > 0`
    and `0.0` otherwise. The function throws an `ArgumentError` when
    `length(feed_schedule) != round(Int, t_final/Δt_save)` or when an entry is negative.
  - `sample_policies(rng::AbstractRNG, number_of_runs::Int)::Matrix{Float64}` returns one row per
    run with the columns `F_max`, `Glc_min`, and `Glc_max`. It draws run by run, and within each
    run in the column order, each entry as `lower + (upper - lower) * rand(rng)` over the
    Global Constraints ranges.
  - `add_assay_noise(s::Matrix{Float64}, rng::AbstractRNG; cv::Float64 = 0.05)::Matrix{Float64}`
    multiplies entry `(k, j)` by `1 + cv * randn(rng)`. It draws row by row, and within each row
    column by column.
  - `scale_columns(M, lower, upper)::Matrix{Float64}` and `unscale_columns(M, lower, upper)::Matrix{Float64}`,
    copied from CHEME 5800 `Utility.jl`.

- [ ] **Step 1: Write the failing tests** in `instructor/validation/test_package_late_chain.jl`

```julia
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Test, Random, LinearAlgebra, Statistics, Flux, JLD2
const FB = VLDataScienceMachineLearningPackage.FedBatchBioreactor
const S0 = [10.0, 0.3, 25.0, 8.0, 0.0, 0.0, 0.0]
const CHEME5800_BIOREACTOR = normpath(joinpath(@__DIR__, "..", "..", "..",
    "CHEME-5800-CourseRepository-Fall-2026", "weeks", "week-15", "L15d", "src", "Bioreactor.jl"))

@testset "the bioreactor simulator reproduces CHEME 5800 L15d" begin
    if isfile(CHEME5800_BIOREACTOR)
        Base.include(Main, CHEME5800_BIOREACTOR) # defines Main.L15dBioreactor
        for (F, low, high) ∈ [(0.2, 3.0, 20.0), (0.05, 1.5, 12.0), (0.45, 4.8, 29.0)]
            ours = FB.simulate(FB.build_parameters(F_max = F, Glc_min = low, Glc_max = high); s₀ = S0, t_final = 336.0, Δt_save = 1.0)
            theirs = Main.L15dBioreactor.simulate(Main.L15dBioreactor.build_parameters(F_max = F, Glc_min = low, Glc_max = high); s₀ = S0, t_final = 336.0, Δt_save = 1.0)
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
    @test noisy[1, 2] == 2.0 * (1.0 + 0.05 * (randn(reference); randn(reference))) # row 1 first
    @test noisy[2, 1] == 0.0 # the noise is relative
    M = rand(Xoshiro(1), 6, 3); lower = vec(minimum(M; dims = 1)); upper = vec(maximum(M; dims = 1))
    @test FB.unscale_columns(FB.scale_columns(M, lower, upper), lower, upper) ≈ M
end
```

- [ ] **Step 2: Run the tests and watch them fail**

Run: the package test command.
Expected: an error at the first testset, `UndefVarError: FedBatchBioreactor`.

- [ ] **Step 3: Write `code/src/FedBatchBioreactor.jl`**

Port the CHEME 5800 `Bioreactor.jl`: the struct, `build_parameters(...)`, the balances, the two
pump callbacks, `pump_fractions(...)`, and the policy mode of `simulate(...)`. Take the solver from
`OrdinaryDiffEqTsit5`, and add the `feed` field. The schedule mode works on a `deepcopy` of `p`,
so the caller's parameters do not change. It integrates one interval at a time, with no pump
callbacks: for interval `k` it sets `pump = 1.0` and `F_max = feed_schedule[k]`, and it starts from
the state at the end of the interval before. The balances stay as they are. Add
`sample_policies(...)`, `add_assay_noise(...)`, `scale_columns(...)`, and `unscale_columns(...)`
with the draw orders in Interfaces. Wire the package and docs files as the Files list says.

- [ ] **Step 4: Run the tests and watch them pass**

Run: the package test command, then `test_package_weeks_01_04.jl` and `test_package_weeks_05_15.jl`.
Expected: every testset passes, with no failures and no errors.

- [ ] **Step 5: Commit**

```bash
git add code/src/FedBatchBioreactor.jl code/src/VLDataScienceMachineLearningPackage.jl code/Project.toml Manifest.toml docs/src/library.md instructor/validation/test_package_late_chain.jl
git commit -m "Add the fed-batch bioreactor simulator to the course package, with a feed-schedule mode"
```

---

### Task 2: The diagonal state space layer and the causal convolution

**Files:**
- Create: `code/src/DiagonalStateSpace.jl`
- Modify: `code/src/Types.jl` (the layer type), `code/src/Factory.jl` (its `build(...)` method),
  `code/src/VLDataScienceMachineLearningPackage.jl` (`import ChainRulesCore`, the include after
  `StructuredStateSpace.jl`, and the exports), and `code/Project.toml` (`ChainRulesCore = "1"`),
  then run `Pkg.resolve()`
- Test: append to `instructor/validation/test_package_late_chain.jl`

**Interfaces:**
- Consumes: the package's existing `discretize(...)` generic function (`GeneNetworks.jl`); this
  task adds a method to it.
- Produces:
  - `legs_normal_modes(number_of_modes::Int)::Tuple{Vector{ComplexF64}, Vector{ComplexF64}}` returns
    `(Λ, b)`. These are the eigenvalues with a positive imaginary part of the normal part
    `S = A + P Pᵀ` of the LegS matrix of size `N = 2 * number_of_modes`, and the matching input
    weights `(V \ b_legs)[keep]`, where `V` holds the eigenvectors of `S`. For `n, k = 0, …, N-1`,
    the LegS matrix has `A[n, k] = -sqrt((2n+1)(2k+1))` below the diagonal, `-(n+1)` on it, and `0`
    above it, with `P[n] = sqrt(n + 1/2)` and `b_legs[n] = sqrt(2n + 1)`. Keep the order that
    `eigen` returns.
  - `struct MyDiagonalStateSpaceLayer{T<:AbstractFloat}` holds `a`, `ω`, `Br`, `Bi`, `Cr`, and `Ci`
    (each a `Matrix{T}` of size modes × channels), `logΔ::Vector{T}` (one step per channel), and
    `D::Vector{T}` (one skip weight per channel). Mode `n` of channel `c` has the eigenvalue
    `Λ = -exp(a[n, c]) + im * ω[n, c]` and the step `Δ = exp(logΔ[c])`.
  - `build(MyDiagonalStateSpaceLayer, (channels = …, modes = …, Δ_min = …, Δ_max = …, rng = …, precision = Float32))`
    starts every channel at `legs_normal_modes(modes)`, with `a = log(-real(Λ))`, `ω = imag(Λ)`,
    `Br = real(b)`, and `Bi = imag(b)`. It then draws, in this order:
    `logΔ[c] = log(Δ_min) + (log(Δ_max) - log(Δ_min)) * rand(rng)` for each channel,
    `Cr = 0.5 * randn(rng, modes, channels) / sqrt(modes)`, `Ci` the same way, and
    `D = randn(rng, channels)`.
  - `discretize(layer::MyDiagonalStateSpaceLayer{T})::Tuple{Matrix{Complex{T}}, Matrix{Complex{T}}}`
    returns the zero-order hold `Ā = exp(Δ Λ)` and `B̄ = (Ā - 1) / Λ * (Br + im Bi)`, entry by entry.
  - `state_kernels(layer, L::Int)::Tuple{Matrix{T}, Matrix{T}}` returns the real and the imaginary
    parts of `B̄ Ā^(j-1)` for `j = 1, …, L`. Each matrix is `L × (modes * channels)`, and mode `n`
    of channel `c` is column `(c - 1) * modes + n`.
  - `convolution_kernel(layer, L::Int)::Matrix{T}` returns the `L × channels` kernel
    `K[j, c] = Re(Σₙ (Cr + im Ci)[n, c] B̄[n, c] Ā[n, c]^(j-1))`.
  - `causal_convolution(K::AbstractMatrix{T}, U::AbstractArray{T,3})::Array{T,3}` takes `U` of size
    channels × L × batch and `K` of size L × channels, and returns
    `Y[c, k, b] = Σ_{j=1..k} K[k-j+1, c] U[c, j, b]`. It throws a `DimensionMismatch` unless
    `size(K) == (size(U, 2), size(U, 1))`. A `ChainRulesCore.rrule` gives both gradients, so
    Zygote never differentiates the loops. The forward pass multiplies each channel's
    time × batch slice by the lower-triangular Toeplitz matrix of `K[:, c]` with `mul!`. The
    pullback multiplies by its transpose for `dU`, and sums the diagonals of `dY_c U_cᵀ` for `dK`.
  - `(layer::MyDiagonalStateSpaceLayer{T})(U::AbstractArray{T,3})::Array{T,3}` returns
    `causal_convolution(convolution_kernel(layer, size(U, 2)), U) .+ layer.D .* U`.
  - `run_recurrence(layer::MyDiagonalStateSpaceLayer, U::AbstractMatrix)::Matrix` takes one input
    sequence (channels × L) and steps the complex states: `x₀ = 0`, `x_k = Ā x_{k-1} + B̄ u_k`, and
    `y_k = Re(Σₙ C x_k) + D u_k`. It uses no convolution. The tests use it, and so will the lecture.
- Ruling recorded with this plan: the convolution uses Toeplitz products, not FFTs. At the
  sequence lengths in this plan (336 and 128), the products cost about as much as FFTs and need no
  FFT plan. If wrong, a later lab with much longer sequences needs an FFT version.

- [ ] **Step 1: Append the failing tests**

```julia
function direct_convolution(K, U)
    (C, L, B) = size(U); Y = zeros(eltype(U), C, L, B)
    for c ∈ 1:C, b ∈ 1:B, k ∈ 1:L, j ∈ 1:k
        Y[c, k, b] += K[k - j + 1, c] * U[c, j, b]
    end
    return Y
end
function direct_gradients(K, U, dY)
    (C, L, B) = size(U); dK = zeros(size(K)); dU = zeros(size(U))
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
        K = randn(rng, L, C); U = randn(rng, C, L, B); dY = randn(rng, C, L, B)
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
```

- [ ] **Step 2: Run the tests and watch them fail**

Run: the package test command.
Expected: the Task 1 testsets pass, then `UndefVarError: legs_normal_modes`.

- [ ] **Step 3: Implement the Interfaces block** in `code/src/DiagonalStateSpace.jl`, `Types.jl`,
  and `Factory.jl`, with docstrings in the package style.

- [ ] **Step 4: Run the tests and watch them pass**

Run: the package test command, then the two existing package tests.
Expected: every testset passes.

- [ ] **Step 5: Commit**

```bash
git add code/src code/Project.toml Manifest.toml instructor/validation/test_package_late_chain.jl
git commit -m "Add the diagonal state space layer and its causal convolution to the course package"
```

---

### Task 3: The deep S4 model

**Files:**
- Modify: `code/src/Types.jl`, `code/src/Factory.jl`, `code/src/DiagonalStateSpace.jl`,
  `code/src/VLDataScienceMachineLearningPackage.jl` (exports)
- Test: append to `instructor/validation/test_package_late_chain.jl`

**Interfaces:**
- Consumes: Task 2's layer, `build(MyDiagonalStateSpaceLayer, …)`, `discretize(layer)`, and the
  layer call; NNlib's `gelu` (already a package dependency).
- Produces:
  - `struct MyDeepStateSpaceModel{T<:AbstractFloat}` holds `Win::Matrix{T}` (width × inputs),
    `bin::Vector{T}`, `layers::Vector{MyDiagonalStateSpaceLayer{T}}`, `Wmix::Vector{Matrix{T}}`
    (width × width, one per layer), `bmix::Vector{Vector{T}}`, `Wout::Matrix{T}`
    (outputs × width), and `bout::Vector{T}`.
  - `build(MyDeepStateSpaceModel, (inputs = …, outputs = …, width = …, modes = …, layers = …, Δ_min = …, Δ_max = …, rng = …, precision = Float32))`.
    `Win` and `Wout` are Glorot-uniform: uniform on `±sqrt(6 / (fan_in + fan_out))`. Each `Wmix`
    is `0.5` times Glorot-uniform, and every bias starts at zero. The draw order is `Win`, then
    for each layer its parameters and then its `Wmix`, then `Wout`.
  - `(model::MyDeepStateSpaceModel{T})(U::AbstractArray{T,3})::Array{T,3}` maps
    `(inputs, L, batch)` to `(outputs, L, batch)`. It starts with `Z = Win u + bin` at every step.
    For each layer, it computes `Y = layer(Z)` and then `Z = Z + Wmix gelu(Y) + bmix`. The output
    is `Wout Z + bout`. This is the design of the 2026-12-09 test that reached 0.0125.
  - `run_recurrence(model::MyDeepStateSpaceModel, U::AbstractMatrix)::Matrix` takes one input
    sequence (inputs × L) and steps every layer's complex state at each time step, with no
    convolution.

- [ ] **Step 1: Append the failing tests**

```julia
delay_loss(model, U, Y) = Flux.mse(model(U), Y)

@testset "the deep S4 model's convolution equals its recurrence" begin
    model = build(MyDeepStateSpaceModel, (inputs = 2, outputs = 3, width = 6, modes = 4, layers = 2, Δ_min = 0.01, Δ_max = 1.0, rng = Xoshiro(11), precision = Float64))
    U = randn(Xoshiro(12), 2, 40, 1)
    @test maximum(abs.(model(U)[:, :, 1] .- run_recurrence(model, U[:, :, 1]))) <= 1e-10
end

@testset "the deep S4 model learns a five-step delay" begin
    model = build(MyDeepStateSpaceModel, (inputs = 1, outputs = 1, width = 8, modes = 4, layers = 1, Δ_min = 0.01, Δ_max = 1.0, rng = Xoshiro(13), precision = Float32))
    U = randn(Xoshiro(14), Float32, 1, 64, 16)
    Y = zeros(Float32, 1, 64, 16); Y[:, 6:end, :] .= U[:, 1:(end - 5), :]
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
```

- [ ] **Step 2: Run the tests and watch them fail**

Run: the package test command.
Expected: the Task 1 and 2 testsets pass, then `UndefVarError: MyDeepStateSpaceModel`.

- [ ] **Step 3: Implement the Interfaces block**, with docstrings in the package style.

- [ ] **Step 4: Run the tests, the docs build, and the existing checks**

Run: the package test command, the two existing package tests, the week 13 suite, and
`julia --project=docs docs/make.jl > /private/tmp/docs-build.log 2>&1` (the docs environment
develops `code/`).
Expected: every testset passes. The docs log names none of the new exports in a missing-docstring
warning: `grep -E "FedBatchBioreactor|legs_normal_modes|MyDiagonalStateSpaceLayer|MyDeepStateSpaceModel|causal_convolution|convolution_kernel|state_kernels|run_recurrence"`
finds no line with "missing" or "undocumented".

- [ ] **Step 5: Commit**

```bash
git add code/src instructor/validation/test_package_late_chain.jl
git commit -m "Add the deep S4 model to the course package"
```

---

### Task 4: The L13d runs and the fixed LegS baseline

**Files:**
- Create: `weeks/week-13/L13d/src/Runs.jl` (module `L13dRuns`)
- Create: `weeks/week-13/L13d/src/Emulators.jl` (module `L13dEmulators`; Task 4 writes the
  fixed LegS part only)
- Create: `instructor/models/build_l13d.jl` (Task 4 writes the run file part only)
- Create: `weeks/week-13/L13d/data/l13d_runs.jld2` (written by the script)
- Test: create `instructor/validation/test_week_13_models.jl`

**Interfaces:**
- Consumes: Task 1's `FedBatchBioreactor` functions; the package's `MyMimoLegSHippoModel`,
  `build`, `rollout`, and `fit_readout!` (`StructuredStateSpace.jl`).
- Produces (`L13dRuns`):
  - The constants `NUMBER_OF_RUNS = 50`, `NUMBER_OF_TRAINING_RUNS = 40`, and `WARMUP_HOURS = 48`.
  - `build_runs()::NamedTuple` has the fields `states` and `measurements`
    (`Vector{Matrix{Float64}}`, 337 × 7 each, noise-free and noisy), `policies` (50 × 3), `pumps`
    (`Vector{Vector{Float64}}`, 336 each), `train` and `test` (sorted `Vector{Int}`), `lower` and
    `upper` (7 entries: the column minimum and maximum over the training measurements), and
    `policy_lower` and `policy_upper` (3 entries: the same over the training policies). The
    procedure is the CHEME 5800 one:
    1. `rng = Xoshiro(5800)` and `policies = FedBatchBioreactor.sample_policies(rng, 50)`.
    2. Simulate each policy in the policy mode.
    3. `order = randperm(rng, 50)`, `train = sort(order[1:40])`, and `test = sort(order[41:50])`.
    4. `noise = Xoshiro(5801)`, then `add_assay_noise` run by run, in run order.
  - `save_runs(path::String, data::NamedTuple)` and `load_runs(path::String)::NamedTuple` write and
    read every field as a plain array.
  - `controls(data, i::Int)::Matrix{Float64}` (5 × 336) has these rows: the scaled policy of
    run `i` (3 rows, constant in time, scaled by `policy_lower` and `policy_upper`), then `pump[k]`,
    then `pump[k]` times the scaled `F_max`.
  - `measured_targets(data, i)::Matrix{Float64}` (7 × 336) holds the scaled measurements of
    hours 1 to 336, which are rows 2 to 337, transposed.
  - `true_states(data, i)::Matrix{Float64}` (7 × 336) holds the scaled noise-free states of
    hours 1 to 336.
  - `whole_run_error(forecast::AbstractMatrix{<:Real}, data, i)::Float64` is the root mean squared
    error between `forecast[:, 49:336]` and `true_states(data, i)[:, 49:336]`. This is the CHEME
    5800 score window, after the 48-hour warm-up.
  - `final_titer_error(forecast, data, i)::Float64` is
    `(unscaled forecast titer at hour 336 - states[i][337, 5]) / states[i][337, 5]`.
  - `score(forecasts::Vector{<:AbstractMatrix}, data)::NamedTuple` returns
    `(whole_run_error, final_titer_error)`: the mean of the first, and the mean absolute value of
    the second, over the test runs. The forecasts come in the order of `data.test`.
- Produces (`L13dEmulators`, Task 4 part):
  - `Emulators.jl` reaches the run functions with `using ..L13dRuns`, so `Runs.jl` is included
    first, in the test and later in the meeting's `Include.jl`.
  - `fit_fixed_linear(data; h::Int = 8, δ::Float64 = 1e-4)::MyMimoLegSHippoModel` builds the LegS
    model `(h = 8, d_in = 5, d_out = 7, Δt = 1.0, discretization = :bilinear)`, runs `rollout`
    over the transposed controls of each training run, and fits `C` with `fit_readout!` on the
    stacked states and measured targets. This is the CHEME 5800 model in the L13d setting.
  - `forecast(model::MyMimoLegSHippoModel, data, i)::Matrix{Float64}` (7 × 336).

- [ ] **Step 1: Write the failing tests** in `instructor/validation/test_week_13_models.jl`

```julia
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Test, Random, Statistics, Flux, JLD2, TOML
const L13D = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13d"))
include(joinpath(L13D, "src", "Runs.jl")); include(joinpath(L13D, "src", "Emulators.jl"))
using .L13dRuns, .L13dEmulators
const DATA = load_runs(joinpath(L13D, "data", "l13d_runs.jld2"))

@testset "the L13d run file equals a fresh simulation" begin
    fresh = build_runs()
    @test fresh.train == DATA.train && fresh.test == DATA.test
    @test length(DATA.train) == 40 && length(DATA.test) == 10 && sort(vcat(DATA.train, DATA.test)) == 1:50
    @test fresh.policies == DATA.policies
    @test maximum(maximum(abs.(fresh.measurements[i] .- DATA.measurements[i])) for i ∈ 1:50) <= 1e-12
end

@testset "the fixed LegS memory with a linear output reproduces the 2026-12-09 test" begin
    model = fit_fixed_linear(DATA)
    result = score([forecast(model, DATA, i) for i ∈ DATA.test], DATA)
    @test abs(result.whole_run_error - 0.2265) <= 0.002
    @test abs(result.final_titer_error - 0.592) <= 0.01
end
```

- [ ] **Step 2: Run the tests and watch them fail**

Run: the week 13 model test command.
Expected: an error, because `weeks/week-13/L13d/src/Runs.jl` does not exist.

- [ ] **Step 3: Write `Runs.jl`, the fixed LegS part of `Emulators.jl`, and the run file part of
  `instructor/models/build_l13d.jl`**, then run
  `julia --startup-file=no --project=. instructor/models/build_l13d.jl runs`.
  Expected: the script writes `weeks/week-13/L13d/data/l13d_runs.jld2` (about 2 MB) and prints
  `RUNS-SAVED`.

- [ ] **Step 4: Run the tests and watch them pass**

Run: the week 13 model test command, then the week 13 suite.
Expected: both pass. The baseline prints a whole-run error of about 0.2265 and a final-titer
error of about 0.592, the spec's first evidence row (0.227 and 59%).

- [ ] **Step 5: Commit**

```bash
git add weeks/week-13/L13d instructor/models/build_l13d.jl instructor/validation/test_week_13_models.jl
git commit -m "Add the L13d bioreactor runs and the fixed LegS baseline"
```

---

### Task 5: The three trained L13d emulators

**Files:**
- Modify: `weeks/week-13/L13d/src/Emulators.jl`, `instructor/models/build_l13d.jl`
- Create (written by the script): `weeks/week-13/L13d/data/l13d_fixed_nonlinear.jld2`,
  `l13d_learned_linear.jld2`, and `l13d_deep_s4.jld2`, and `instructor/models/l13d-report.toml`
- Test: append to `instructor/validation/test_week_13_models.jl`

**Interfaces:**
- Consumes: Task 4's `L13dRuns` functions and `fit_fixed_linear(...)`; Tasks 2 and 3's layer,
  `state_kernels`, `causal_convolution`, and `MyDeepStateSpaceModel`.
- Produces (`L13dEmulators`):
  - `struct MyFixedMemoryNonlinearModel` holds `Ā` and `B̄` (the fixed LegS matrices, Float32),
    `C` (7 × 40), `W1` (64 × 40), `b1`, `W2` (64 × 64), `b2`, and `W3` (7 × 64). Declare it with
    `Flux.@layer MyFixedMemoryNonlinearModel trainable = (C, W1, b1, W2, b2, W3)`. The readout of
    a state `x` is `C x + W3 gelu(W2 gelu(W1 x + b1) + b2)`.
    `build_fixed_nonlinear(fixed::MyMimoLegSHippoModel; width::Int = 64, rng::AbstractRNG)`
    copies `C` from the ridge fit, makes `W1` and `W2` Glorot-uniform, and sets `W3` and the biases
    to zero, so the model starts exactly at the Task 4 baseline. Training reads the fixed LegS
    states, which are computed once.
  - `struct MyLearnedLinearModel` holds `memory::MyDiagonalStateSpaceLayer{Float32}` (5 channels,
    4 modes), `W` (7 × 40), `D` (7 × 5), and `b` (7). The output at step `k` is
    `W [Re x_k; Im x_k] + D u_k + b`, where `x_k` holds the memory's complex states, from
    `state_kernels` and `causal_convolution` with each input channel repeated `modes` times. The
    memory's `Cr`, `Ci`, and `D` fields are not used. `build_learned_linear(data; modes::Int = 4, rng::AbstractRNG)`
    starts the steps between 0.01 and 1, and fits `W`, `D`, and `b` by ridge regression
    (`δ = 1e-4`) on the starting states of the training runs, as the 2026-12-09 test did.
  - `build_deep(; width::Int = 32, modes::Int = 8, layers::Int = 2, rng::AbstractRNG)` returns the
    Task 3 model with 5 inputs, 7 outputs, and steps between 0.01 and 1, in Float32.
  - `forecast(model, data, i)::Matrix{Float32}` (7 × 336), one method for each of the three types.
  - `train!(model, data; iterations::Int, η::Float64)::Vector{Float32}` runs full-batch Adam over
    the 40 training runs on the mean squared error against `measured_targets`. It converts the data
    to Float32 once and returns the loss of each iteration. The defaults are:
    fixed nonlinear, 1500 iterations at `1e-3`; learned linear, 1500 at `2e-3`; deep S4, 1000 at
    `2e-3`. These are fewer than the 2026-12-09 test used (3000, 2000, and 3000), to meet the
    budget.
  - `save_model(path::String, model; seconds::Float64, losses::Vector{Float32})` and
    `load_model!(model, path::String)` use the Global Constraints checkpoint format, and
    `load_model!` returns the model.
- The script `build_l13d.jl all` writes the runs, fits the baseline, and builds and trains the three
  models with seed 1. It times each `train!` call in one fresh process, saves the three
  checkpoints, and writes `instructor/models/l13d-report.toml`. The report has one table per model
  with `seconds`, `iterations`, `parameters`, `whole_run_error`, and `final_titer_error`.

- [ ] **Step 1: Append the failing tests**

```julia
function load_scores()
    fixed = fit_fixed_linear(DATA)
    models = Dict(
        "fixed_linear" => fixed,
        "fixed_nonlinear" => load_model!(build_fixed_nonlinear(fixed; rng = Xoshiro(1)), joinpath(L13D, "data", "l13d_fixed_nonlinear.jld2")),
        "learned_linear" => load_model!(build_learned_linear(DATA; rng = Xoshiro(1)), joinpath(L13D, "data", "l13d_learned_linear.jld2")),
        "deep_s4" => load_model!(build_deep(; rng = Xoshiro(1)), joinpath(L13D, "data", "l13d_deep_s4.jld2")))
    scores = Dict(name => score([forecast(model, DATA, i) for i ∈ DATA.test], DATA) for (name, model) ∈ models)
    return models, scores
end

@testset "the four L13d emulators separate as the spec's evidence says" begin
    (models, s) = load_scores()
    @test s["fixed_nonlinear"].whole_run_error <= 0.195
    @test s["fixed_nonlinear"].whole_run_error <= s["fixed_linear"].whole_run_error - 0.025
    @test s["learned_linear"].whole_run_error <= 0.07 && s["learned_linear"].final_titer_error <= 0.20
    @test s["deep_s4"].whole_run_error <= 0.025 && s["deep_s4"].final_titer_error <= 0.05
    @test s["fixed_linear"].whole_run_error > s["fixed_nonlinear"].whole_run_error > s["learned_linear"].whole_run_error > s["deep_s4"].whole_run_error
    for name ∈ ("fixed_nonlinear", "learned_linear", "deep_s4")
        @test eltype(forecast(models[name], DATA, DATA.test[1])) == Float32
    end
end

@testset "each L13d model trains within the budget" begin
    report = TOML.parsefile(joinpath(@__DIR__, "..", "models", "l13d-report.toml"))
    seconds = [report[name]["seconds"] for name ∈ ("fixed_nonlinear", "learned_linear", "deep_s4")]
    @test all(seconds .<= 120)
    @test sum(seconds) <= 360
end
```

- [ ] **Step 2: Run the tests and watch them fail**

Run: the week 13 model test command.
Expected: the Task 4 testsets pass, then `UndefVarError: build_fixed_nonlinear`.

- [ ] **Step 3: Implement the Interfaces block, then train**

Run: `julia --startup-file=no --project=. instructor/models/build_l13d.jl all > /private/tmp/l13d-build.log 2>&1`
Expected: three checkpoints and the report are written, and the log ends with `MODELS-SAVED`.
If a model misses its budget, lower its iterations, and its learning rate only if needed. If a
model misses its accuracy gate within the budget, keep the budget and loosen that gate the least
amount that still keeps the strict order of the four models. Ledger either change as a ruling.

- [ ] **Step 4: Run the tests and watch them pass**

Run: the week 13 model test command, then the package test command and the week 13 suite.
Expected: every testset passes.

- [ ] **Step 5: Commit**

```bash
git add weeks/week-13/L13d instructor/models instructor/validation/test_week_13_models.jl
git commit -m "Train the three L13d emulators within the five-minute budget and save their checkpoints"
```

---

### Task 6: The deep S4 language model of the L13c example

**Files:**
- Create: `weeks/week-13/L13c/src/S4LanguageModel.jl` (module `L13cS4LanguageModel`)
- Create: `instructor/models/train_l13c.jl`
- Create (written by the script): `weeks/week-13/L13c/data/s4lm_d64_m32_l4_c128.jld2` and
  `instructor/models/l13c-report.toml`
- Test: append to `instructor/validation/test_week_13_models.jl`

**Interfaces:**
- Consumes: Task 2's `MyDiagonalStateSpaceLayer` and its call; L13b's `Shakespeare.jl`
  (`build_vocab`, `encode`, `sample_batch`) and its NanoGPT files, which only the script and the
  test include. The S4 model file does not depend on L13b.
- Produces:
  - `struct S4Block` holds `ln1::LayerNorm`, `memory::MyDiagonalStateSpaceLayer{Float32}`,
    `mix::Dense` (d → d), `ln2::LayerNorm`, and `ffn::Chain` (`Dense(d => 4d, gelu)`, `Dense(4d => d)`).
    It has `Flux.@layer S4Block`. Its forward pass on `(d, T, B)` is the NanoGPT block with the
    attention replaced: `Y = X + mix(gelu(memory(ln1(X))))`, then `Z = Y + ffn(ln2(Y))`.
  - `struct S4LanguageModel` holds `tok_emb::Matrix{Float32}` (d × vocabulary),
    `blocks::Vector{S4Block}`, `ln_final::LayerNorm`, `lm_head::Dense` (no bias), and
    `ctx_len::Int`. It has `Flux.@layer S4LanguageModel trainable = (tok_emb, blocks, ln_final, lm_head)`.
    There is no position embedding, because the state space layer already tracks time.
  - `S4LanguageModel(vocab_size::Int, d_model::Int, modes::Int, n_layers::Int, ctx_len::Int; rng::AbstractRNG)`
    is an outer constructor function. The embedding is `randn * 1/sqrt(d)`, as in NanoGPT, and the
    memory steps start between 0.001 and 0.1, the S4 default for text.
  - `(m::S4LanguageModel)(X_ids::AbstractMatrix{<:Integer})` returns logits `(V, T, B)`.
    `s4lm_loss(m, X_ids, Y_ids)::Float32` is the NanoGPT cross-entropy, and
    `n_parameters(m)::Int = sum(length, Flux.trainables(m))`.
  - `generate(m, prompt_ids::Vector{Int}, n_new::Int; temperature::Float64 = 1.0, rng::AbstractRNG)::Vector{Int}`
    returns the prompt followed by `n_new` ids. It reads the last `ctx_len` ids, picks greedily
    when `temperature == 0`, and otherwise samples from the softmax of `logits / temperature`.
  - `validation_loss(loss_function, model, validation_ids::Vector{Int}, ctx_len::Int)::Float64` is
    the mean cross-entropy over every non-overlapping window of `ctx_len + 1` characters of the
    validation split (windows start at 1, `1 + ctx_len`, …). The script and the test score both
    models with it.
- The settings are `d_model = 64`, `modes = 32`, `n_layers = 4`, `ctx_len = 128`, and
  `d_ff = 256`, for 208,128 parameters against NanoGPT's 215,552. Training copies the L13b
  NanoGPT loop: seed 42 for the weights and the batches, Adam `3f-3`, 20 epochs of 500
  iterations, batch 32, the 90/10 split, and a one-batch validation loss after each epoch for
  `val_history`. The checkpoint saves `model_state`, `train_history`, `val_history`, and
  `minutes`. The report has `parameters` and `validation_loss` for both models, and the S4
  model's `minutes`. The budget is 45 minutes on this machine: an instructor-side run, because
  students train nothing in the example.

- [ ] **Step 1: Append the failing tests**

```julia
const L13C = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13c"))
const L13B = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13b"))
include(joinpath(L13C, "src", "S4LanguageModel.jl")); using .L13cS4LanguageModel
include(joinpath(L13B, "src", "Shakespeare.jl"))

@testset "the L13c S4 language model matches NanoGPT's size and reads Shakespeare" begin
    text = read(joinpath(L13B, "data", "input.txt"), String)
    vocab = build_vocab(text); ids = encode(text, vocab)
    validation_ids = ids[(round(Int, 0.9 * length(ids)) + 1):end] # the L13b lab's split
    model = S4LanguageModel(vocab.vocab_size, 64, 32, 4, 128; rng = Xoshiro(42))
    @test abs(n_parameters(model) - 215_552) <= 0.05 * 215_552
    saved = JLD2.load(joinpath(L13C, "data", "s4lm_d64_m32_l4_c128.jld2"))
    Flux.loadmodel!(model, saved["model_state"])
    loss = validation_loss(s4lm_loss, model, validation_ids, 128)
    @test isfinite(loss) && loss < 2.0 # a uniform guess scores log(65) ≈ 4.17
    sample_ids = generate(model, encode("ROMEO:", vocab), 50; temperature = 0.8, rng = Xoshiro(7))
    @test length(sample_ids) == 56 && all(1 .<= sample_ids .<= vocab.vocab_size)
    @test sample_ids == generate(model, encode("ROMEO:", vocab), 50; temperature = 0.8, rng = Xoshiro(7))
    report = TOML.parsefile(joinpath(@__DIR__, "..", "models", "l13c-report.toml"))
    @test report["s4"]["validation_loss"] ≈ loss atol = 1e-4
    @test haskey(report["nanogpt"], "validation_loss") && report["nanogpt"]["parameters"] == 215_552
end
```

- [ ] **Step 2: Run the tests and watch them fail**

Run: the week 13 model test command.
Expected: the Task 4 and 5 testsets pass, then an error, because `S4LanguageModel.jl` does not
exist.

- [ ] **Step 3: Implement the Interfaces block, then train in the background**

Run: `julia --startup-file=no --project=. instructor/models/train_l13c.jl > /private/tmp/l13c-train.log 2>&1`
Expected: within 45 minutes, the checkpoint and the report are written, and the log ends with
`LANGUAGE-MODEL-SAVED`. The report states which model has the lower validation loss. Ledger that
result: the example notebook reports it, and this plan does not require either model to win.

- [ ] **Step 4: Run the tests and watch them pass**

Run: the week 13 model test command, the package test command, the two existing package tests,
and the week 13 suite.
Expected: every testset passes.

- [ ] **Step 5: Commit**

```bash
git add weeks/week-13/L13c instructor/models instructor/validation/test_week_13_models.jl
git commit -m "Train the deep S4 language model of the L13c example next to NanoGPT"
```
