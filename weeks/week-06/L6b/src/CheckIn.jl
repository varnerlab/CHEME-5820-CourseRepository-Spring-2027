module L6bCheckIn

using DataFrames
using JLD2
using VLDataScienceMachineLearningPackage: checkin_case

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L6b check-in number: the volume-weighted average price of one ticker on the first
trading day of the week 6 market file, `weeks/week-06/data/sp500-daily-vwap-2014-2024.jld2`. The
session code picks the ticker with `checkin_case(session_code, n)`, where `n` is the number of
tickers in the file, in alphabetical order, so every laptop prints the same number for the same
session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L6b check-in on Canvas, rounded to 2 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # load the market file, and list its tickers in alphabetical order -
    dataset = load(joinpath(@__DIR__, "..", "..", "data", "sp500-daily-vwap-2014-2024.jld2"))["dataset"]
    tickers = sort(collect(keys(dataset)))

    # pick one ticker with the session code -
    ticker = tickers[checkin_case(session_code, length(tickers))]

    # return the price of that ticker on the first trading day -
    return round(dataset[ticker][1, :volume_weighted_average_price]; digits = 2)
end

end
