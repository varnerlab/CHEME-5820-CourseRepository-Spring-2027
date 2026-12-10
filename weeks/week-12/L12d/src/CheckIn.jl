module L12dCheckIn

using VLDataScienceMachineLearningPackage: checkin_case
using Random: Xoshiro

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L12d check-in number: the maximum feed rate, in mL/h, of one of the 50 feed policies that
the lab draws. The lab seeds the random number generator with `42`, then draws three numbers for each
policy in turn: the maximum feed rate, from 0.01 to 0.50 L/h, the lower glucose threshold, and the
upper glucose threshold. The session code picks the policy with `checkin_case(session_code, 50)`, so
every laptop prints the same number for the same session code. The number does not come from the saved
model `data/lstm_best_model.jld2`, so a student who trains a new LSTM prints the same number.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L12d check-in on Canvas, rounded to 1 decimal, as the lab's
  tables show the maximum feed rate.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # pick one of the lab's 50 feed policies with the session code -
    picked = checkin_case(session_code, 50)

    # draw the feed policies in the lab's order, through the picked policy. The lab calls
    # Random.seed!(42), which starts the same sequence of random numbers as Xoshiro(42) -
    generator = Xoshiro(42)
    F_max = 0.0
    for i ∈ 1:picked
        F_max = 0.01 + rand(generator) * (0.50 - 0.01) # the maximum feed rate (L/h)
        rand(generator) # the lower glucose threshold, which the check-in number does not use
        rand(generator) # the upper glucose threshold, which the check-in number does not use
    end

    # return the maximum feed rate in mL/h -
    return round(F_max * 1000; digits = 1)
end

end
