# Instructor-only script: builds weeks/week-04/data/sp500-daily-vwap-2014-2024.jld2. Students never run it.
#
# Source: ../CHEME-5660-CourseRepository-Fall-2026/code/src/data/SP500-Daily-OHLC-1-3-2014-to-12-31-2024.jld2,
# daily prices of S&P 500 firms from January 3, 2014, to December 31, 2024 (data from Polygon.io).
# The source file is about 88 MB, which is too large to ship in every week 4 bundle.
#
# The script keeps only the firms that have a price on every trading day (the most rows), and only
# the column volume_weighted_average_price of each firm, so that log_growth_matrix(dataset, tickers)
# runs unchanged on the result.
#
# Run from the repository root:
#   julia --startup-file=no --project=. instructor/data/make_week04_market.jl

include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using FileIO, JLD2, DataFrames

const SOURCE = normpath(joinpath(@__DIR__, "..", "..", "..", "CHEME-5660-CourseRepository-Fall-2026",
    "code", "src", "data", "SP500-Daily-OHLC-1-3-2014-to-12-31-2024.jld2"))
const TARGET = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-04", "data", "sp500-daily-vwap-2014-2024.jld2"))

"""
    make_market(source::String, target::String)

Keep the full-length firms and their volume-weighted average price, and save them to `target`.
"""
function make_market(source::String, target::String)
    original = load(source)["dataset"]
    number_of_days = 0
    for frame ∈ values(original)
        number_of_days = max(number_of_days, nrow(frame))
    end
    dataset = Dict{String, DataFrame}()
    for (ticker, frame) ∈ original
        if nrow(frame) == number_of_days
            dataset[ticker] = DataFrame(volume_weighted_average_price = frame[:, :volume_weighted_average_price])
        end
    end
    mkpath(dirname(target))
    jldsave(target; dataset = dataset)
    println("wrote $(target): $(length(dataset)) firms, $(number_of_days) trading days, $(filesize(target)) bytes")
end

make_market(SOURCE, TARGET)
