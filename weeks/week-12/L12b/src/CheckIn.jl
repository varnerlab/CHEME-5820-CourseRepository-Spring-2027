module L12bCheckIn

using VLDataScienceMachineLearningPackage: checkin_case
using JLD2: load

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L12b check-in number: one entry of the recurrent weight matrix `U` of the saved
Elman RNN in `data/elman_best_model.jld2`. The 64 × 64 matrix has 4,096 entries, counted down
each column in turn. The session code picks the entry with `checkin_case(session_code, 4096)`, so
every laptop prints the same number for the same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L12b check-in on Canvas, rounded to 4 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # read the weight matrix from the saved model -
    path = joinpath(@__DIR__, "..", "data", "elman_best_model.jld2")
    weights = load(path, "model_state").U

    # pick one entry with the session code, counting down each column in turn -
    index = checkin_case(session_code, length(weights))
    return round(weights[index]; digits = 4)
end

end
