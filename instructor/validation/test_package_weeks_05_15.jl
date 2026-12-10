# instructor/validation/test_package_weeks_05_15.jl
#
# Tests the course package code that weeks 5 to 15 add: the Boltzmann machines, the week digit
# loaders, the uncorrelated image set, and the Hockin–Mann coagulation model.
#   julia --startup-file=no --project=. instructor/validation/test_package_weeks_05_15.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Test, Random, LinearAlgebra, Statistics, Distributions, JLD2, FileIO, Images

const REPOSITORY = normpath(joinpath(@__DIR__, "..", ".."))
const PKG26_DATA = normpath(joinpath(REPOSITORY, "..", "VLDataScienceMachineLearningPackage.jl", "src", "data"))

# the Boltzmann probability of every state of a small machine, E(s) = -(1/2)sᵀWs - bᵀs -
function boltzmann_probabilities(W::Matrix{Float64}, b::Vector{Float64}, β::Float64)
    n = length(b)
    states = Vector{Vector{Int}}()
    weights = Float64[]
    for code ∈ 0:(2^n - 1)
        s = [((code >> (i - 1)) & 1) == 1 ? 1 : -1 for i ∈ 1:n]
        E = -0.5 * dot(s, W * s) - dot(b, s)
        push!(states, s)
        push!(weights, exp(-β * E))
    end
    return states, weights ./ sum(weights)
end

@testset "simple Boltzmann machine samples the Boltzmann distribution" begin
    W = [0.0 0.8 -0.6; 0.8 0.0 0.5; -0.6 0.5 0.0]
    b = [0.2, -0.3, 0.1]
    model = build(MySimpleBoltzmannMachineModel, (W = W, b = b))
    @test model isa AbstractBoltzmannMachineModel

    Random.seed!(1234)
    T = 20_000
    S = sample(model, [1, 1, 1]; T = T, β = 1.0)
    @test size(S) == (3, T)
    @test all(x -> x == 1 || x == -1, S)

    states, probabilities = boltzmann_probabilities(W, b, 1.0)
    for (s, p) ∈ zip(states, probabilities)
        frequency = count(t -> S[:, t] == s, 1:T) / T
        @test abs(frequency - p) < 0.02
    end
end

@testset "restricted Boltzmann machine samples and learns" begin
    Random.seed!(1234)
    patterns = [1 -1 1 -1; 1 -1 -1 1; 1 -1 1 -1; -1 1 -1 1; -1 1 1 -1; -1 1 -1 1] # 6 pixels × 4 patterns
    model = build(MyRestrictedBoltzmannMachineModel, (W = 0.01 .* randn(6, 3), b = zeros(3), a = zeros(6)))
    (V, H) = sample(model, patterns[:, 1]; T = 5)
    @test size(V) == (6, 5)
    @test size(H) == (3, 5)

    # the reconstruction error: the fraction of pixels that differ after one v → h → v round -
    function reconstruction_error(model, patterns)
        errors = Float64[]
        for repeat ∈ 1:200
            for k ∈ 1:size(patterns, 2)
                (V, _) = sample(model, patterns[:, k]; T = 2)
                push!(errors, mean(V[:, 2] .!= patterns[:, k]))
            end
        end
        return mean(errors)
    end
    before = reconstruction_error(model, patterns)
    trained = learn(model, patterns, Categorical(fill(0.25, 4));
        maxnumberofiterations = 300, T = 2, η = 0.05, batchsize = 4, verbose = false)
    after = reconstruction_error(trained, patterns)
    @test before > 0.4
    @test after < before - 0.2
end

@testset "sample is StatsBase.sample in a notebook that loads StatsBase" begin
    notebook = Module(:NotebookWithStatsBase)
    Core.eval(notebook, :(using StatsBase, VLDataScienceMachineLearningPackage))
    @test Core.eval(notebook, :(sample === StatsBase.sample))
    @test length(Core.eval(notebook, :(sample(1:3, 2)))) == 2
    S = Core.eval(notebook, :(sample(build(MySimpleBoltzmannMachineModel, (W = zeros(2, 2), b = zeros(2))), [1, -1]; T = 3)))
    @test size(S) == (2, 3)
end

@testset "MNIST digits from a week file" begin
    path = joinpath(REPOSITORY, "weeks", "week-03", "data", "mnist-digits-1000.jld2")
    digits = MyMNISTHandwrittenDigitImageDataset(path; number_of_examples = 5)
    @test sort(collect(keys(digits))) == collect(0:9)
    for d ∈ 0:9
        @test size(digits[d]) == (28, 28, 5)
        @test eltype(digits[d]) == Gray{N0f8}
    end
    folder = joinpath(PKG26_DATA, "images-mnist-digits")
    if isdir(folder)
        for d ∈ (0, 7)
            files = sort(filter(f -> endswith(f, ".jpg"), readdir(joinpath(folder, string(d)))))
            for k ∈ 1:5
                @test digits[d][:, :, k] == FileIO.load(joinpath(folder, string(d), files[k]))
            end
        end
    else
        @info "skipped the comparison with the 2026 image folders, which are not on this computer"
    end
    error = try
        MyMNISTHandwrittenDigitImageDataset(path; number_of_examples = 1001)
        nothing
    catch e
        e
    end
    @test error isa ArgumentError
    @test occursin("1001", error.msg) && occursin("1000", error.msg)
end

# read the 2026 USPS text file the way the 2026 loader did: label, then 256 index:value fields -
function read_usps_text(path::String)
    records = Dict{Int, Vector{Float64}}()
    labels = Int[]
    for (n, line) ∈ enumerate(eachline(path))
        fields = split(line, " ")
        push!(labels, parse(Int, fields[1]) - 1)
        values = Dict{Int, Float64}()
        for field ∈ fields[2:end]
            if !isempty(field)
                key, value = split(field, ":")
                values[parse(Int, key)] = parse(Float64, value)
            end
        end
        records[n] = [values[i] for i ∈ 1:256]
    end
    return (records = records, labels = labels)
end

@testset "USPS digits from a week file" begin
    mktempdir() do folder
        pixels = fill(Int32(-1_000_000), 256, 2)
        pixels[4, 1] = Int32(-999_997)
        pixels[9, 1] = Int32(48_299)
        path = joinpath(folder, "two-records.jld2")
        jldsave(path; pixels = pixels, labels = [6, 3])
        data = MyUSPSHandwrittenDigitImageDataset(path)
        @test data.labels == [6, 3]
        @test length(data.records) == 2
        @test data.records[1][4] === -0.999997
        @test data.records[1][9] === 0.048299
        @test data.records[2][1] === -1.0
    end
    source = joinpath(PKG26_DATA, "usps-labels-numbers.data")
    if isfile(source)
        expected = read_usps_text(source)
        mktempdir() do folder
            pixels = zeros(Int32, 256, length(expected.labels))
            for k ∈ 1:length(expected.labels)
                pixels[:, k] = round.(Int32, expected.records[k] .* 1.0e6)
            end
            path = joinpath(folder, "usps.jld2")
            jldsave(path; pixels = pixels, labels = expected.labels)
            data = MyUSPSHandwrittenDigitImageDataset(path)
            @test data.labels == expected.labels
            @test all(k -> data.records[k] == expected.records[k], 1:length(expected.labels))
        end
    else
        @info "skipped the comparison with the 2026 USPS file, which is not on this computer"
    end
end

@testset "uncorrelated black and white images" begin
    images = MyUncorreleatedBlackAndWhiteImageDataset()
    @test size(images) == (28, 28, 100)
    folder = joinpath(REPOSITORY, "code", "src", "data", "images-uncorrelated-bw")
    files = readdir(folder)
    @test length(files) == 100
    for k ∈ 1:100 # every slice holds its image file, the last one included
        @test images[:, :, k] == FileIO.load(joinpath(folder, files[k]))
    end
end

@testset "Hockin–Mann model reproduces its earlier results" begin
    # recorded with HockinMannModel 0.1.0 and OrdinaryDiffEq 6, before the model moved into the package -
    sol = HockinMannModel.simulate(HockinMannModel.HockinMann2002;
        TF_concentration = 25e-12, tspan = (0.0, 1200.0), saveat = 5.0)
    thrombin = HockinMannModel.total_thrombin(HockinMannModel.HockinMann2002, sol)
    i = argmax(thrombin)
    @test thrombin[i] ≈ 7.823809944295334e-7 rtol = 1e-6
    @test sol.t[i] == 160.0

    VIII = HockinMannModel.percent_nominal_to_molar(1.0, :VIII)
    @test VIII ≈ 7.0e-12
    u0 = HockinMannModel.patient_initial_conditions(HockinMannModel.HockinMann2002; TF = 5e-12, VIII = VIII)
    sol = HockinMannModel.simulate(HockinMannModel.HockinMann2002; u0 = u0, tspan = (0.0, 1200.0), saveat = 5.0)
    thrombin = HockinMannModel.total_thrombin(HockinMannModel.HockinMann2002, sol)
    i = argmax(thrombin)
    @test thrombin[i] ≈ 3.1739466936969966e-7 rtol = 1e-6
    @test sol.t[i] == 375.0
end

@testset "the package source names no earlier term in its subfolders" begin
    for (root, _, files) ∈ walkdir(joinpath(REPOSITORY, "code", "src", "HockinMannModel"))
        for file ∈ files
            text = read(joinpath(root, file), String)
            @test !occursin("2026", text)
        end
    end
end
