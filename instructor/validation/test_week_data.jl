# instructor/validation/test_week_data.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Test, JLD2, DataFrames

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
