# instructor/validation/test_week_data.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Test, JLD2, DataFrames, FileIO

const WEEKS = normpath(joinpath(@__DIR__, "..", "..", "weeks"))

@testset "week 3 digits" begin
    path = joinpath(WEEKS, "week-03", "data", "mnist-digits-1000.jld2")
    data = load(path)
    @test size(data["images"]) == (28, 28, 10_000)
    @test eltype(data["images"]) == UInt8
    @test sort(unique(data["labels"])) == collect(0:9)
    @test count(==("train"), data["split"]) == 6_000
    @test count(==("validation"), data["split"]) == 2_000
    @test count(==("test"), data["split"]) == 2_000
    @test filesize(path) < 10_000_000
end

@testset "week 4 market data" begin
    path = joinpath(WEEKS, "week-04", "data", "sp500-daily-vwap-2014-2024.jld2")
    dataset = load(path)["dataset"]
    @test haskey(dataset, "AAPL") && haskey(dataset, "SPY") && haskey(dataset, "UPS")
    @test length(unique(nrow.(values(dataset)))) == 1
    @test names(dataset["SPY"]) == ["volume_weighted_average_price"]
    @test size(log_growth_matrix(dataset, sort(collect(keys(dataset))); Δt = 1.0), 2) == length(dataset)
    @test filesize(path) < 25_000_000
end

# --- weeks 5 to 11 ---------------------------------------------------------------------------- #
const SPRING_2026_LECTURES = normpath(joinpath(@__DIR__, "..", "..", "..", "CHEME-5820-Instances",
    "Spring-2026", "CHEME-5820-Lectures-Spring-2026", "lectures"))

@testset "weeks 5 and 7 USPS digits" begin
    week05 = joinpath(WEEKS, "week-05", "data", "usps-digits.jld2")
    week07 = joinpath(WEEKS, "week-07", "data", "usps-digits.jld2")
    @test read(week05) == read(week07) # the same file in both weeks
    data = MyUSPSHandwrittenDigitImageDataset(week05)
    @test length(data.records) == 7_291
    @test length(data.labels) == 7_291
    @test sort(unique(data.labels)) == collect(0:9)
    @test all(k -> length(data.records[k]) == 256, 1:7_291)
    @test all(k -> all(-1.0 .<= data.records[k] .<= 1.0), 1:7_291)
    @test filesize(week05) < 10_000_000
end

@testset "weeks 7, 11, and 14 copies of the week 3 digits" begin
    week03 = read(joinpath(WEEKS, "week-03", "data", "mnist-digits-1000.jld2"))
    @test read(joinpath(WEEKS, "week-07", "data", "mnist-digits-1000.jld2")) == week03
    @test read(joinpath(WEEKS, "week-11", "data", "mnist-digits-1000.jld2")) == week03
    @test read(joinpath(WEEKS, "week-14", "data", "mnist-digits-1000.jld2")) == week03
end

@testset "week 8 digits, 3,000 of each" begin
    path = joinpath(WEEKS, "week-08", "data", "mnist-digits-3000.jld2")
    data = load(path)
    @test sort(collect(keys(data))) == ["images", "labels"]
    @test size(data["images"]) == (28, 28, 30_000)
    digits3000 = MyMNISTHandwrittenDigitImageDataset(path; number_of_examples = 3000)
    digits1000 = MyMNISTHandwrittenDigitImageDataset(joinpath(WEEKS, "week-03", "data", "mnist-digits-1000.jld2"))
    for d ∈ 0:9
        @test size(digits3000[d]) == (28, 28, 3000)
        @test digits3000[d][:, :, 1:1000] == digits1000[d] # the same first 1,000 images as week 3
    end
    @test filesize(path) < 30_000_000
end

@testset "week 6 market data and face images" begin
    @test read(joinpath(WEEKS, "week-06", "data", "sp500-daily-vwap-2014-2024.jld2")) ==
        read(joinpath(WEEKS, "week-04", "data", "sp500-daily-vwap-2014-2024.jld2"))
    folder = joinpath(WEEKS, "week-06", "L6a", "images")
    files = readdir(folder)
    @test length(files) == 250
    @test all(endswith(".png"), files)
    for file ∈ files
        @test size(FileIO.load(joinpath(folder, file))) == (200, 200)
    end
    source = joinpath(SPRING_2026_LECTURES, "week-6", "L6c", "images")
    if isdir(source) # the same first 250 files, in readdir order, as the 2026 folder
        @test files == readdir(source)[1:250]
        @test all(file -> read(joinpath(folder, file)) == read(joinpath(source, file)), files)
    else
        @info "skipped the comparison with the 2026 face images, which are not on this computer"
    end
end
