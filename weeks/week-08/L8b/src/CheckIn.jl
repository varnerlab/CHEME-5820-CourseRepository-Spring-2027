module L8bCheckIn

using VLDataScienceMachineLearningPackage: checkin_case
using CSV
using DataFrames

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L8b check-in number: the credit utilization ratio, column `Credit_Utilization_Ratio`, of
one record of the credit file `data/credit_score_dataset.csv`. The session code picks the record with
`checkin_case(session_code, 99960)`, so every laptop prints the same number for the same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L8b check-in on Canvas, rounded to 4 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # pick one of the 99,960 records with the session code -
    index = checkin_case(session_code, 99960)

    # load the credit file, and return the credit utilization ratio of the picked record -
    path = joinpath(@__DIR__, "..", "data", "credit_score_dataset.csv")
    credit = CSV.read(path, DataFrame)
    return round(credit[index, :Credit_Utilization_Ratio]; digits = 4)
end

end
