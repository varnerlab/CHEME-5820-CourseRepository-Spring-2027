module L12dCheckIn

using VLDataScienceMachineLearningPackage: checkin_case
using JLD2: load

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L12d check-in number: one entry of the forget-gate input weight matrix `Wf` of the
saved LSTM in `data/lstm_best_model.jld2`. The 128 × 10 matrix has 1,280 entries, counted down
each column in turn. The session code picks the entry with `checkin_case(session_code, 1280)`, so
every laptop prints the same number for the same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L12d check-in on Canvas, rounded to 4 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # read the weight matrix from the saved model -
    path = joinpath(@__DIR__, "..", "data", "lstm_best_model.jld2")
    weights = load(path, "model_state").Wf

    # pick one entry with the session code, counting down each column in turn -
    index = checkin_case(session_code, length(weights))
    return round(weights[index]; digits = 4)
end

end
