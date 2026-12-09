module L4bCheckIn

using DataFrames
using JLD2
using VLDataScienceMachineLearningPackage: checkin_case

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L4b check-in number: the volume-weighted average price of `SPY` on one trading day of
the week 4 market file, `weeks/week-04/data/sp500-daily-vwap-2014-2024.jld2`. The session code
picks the trading day with `checkin_case(session_code, n)`, where `n` is the number of trading days
in the file, so every laptop prints the same number for the same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L4b check-in on Canvas, rounded to 3 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # load the market file, and get the daily prices of SPY -
    dataset = load(joinpath(@__DIR__, "..", "..", "data", "sp500-daily-vwap-2014-2024.jld2"))["dataset"]
    spy = dataset["SPY"]

    # pick one trading day with the session code -
    day = checkin_case(session_code, nrow(spy))

    # return the price of SPY on that day -
    return round(spy[day, :volume_weighted_average_price]; digits = 3)
end

end
