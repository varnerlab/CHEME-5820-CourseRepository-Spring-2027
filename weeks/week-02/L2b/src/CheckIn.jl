module L2bCheckIn

using CSV
using DataFrames
using VLDataScienceMachineLearningPackage: checkin_case

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L2b check-in number: the `x1` coordinate of one point in the two-ring dataset,
`data/rings.csv`. The session code picks the point's row with `checkin_case(session_code, 300)`, so
every laptop prints the same number for the same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L2b check-in on Canvas, rounded to 3 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # load the 300 points, and pick one row with the session code -
    rings = CSV.read(joinpath(@__DIR__, "..", "data", "rings.csv"), DataFrame)
    row = checkin_case(session_code, nrow(rings))

    # return that point's x1 coordinate -
    return round(rings[row, :x1]; digits = 3)
end

end
