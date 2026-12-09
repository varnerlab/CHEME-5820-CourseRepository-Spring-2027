module L1bCheckIn

using Random: Xoshiro
using Statistics: mean
using VLDataScienceMachineLearningPackage: checkin_case

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L1b check-in number: the mean of `10,000` standard normal draws from the random number
generator `Xoshiro(session_code)`, rounded to 3 decimals. The L1b lab has no data file, so the number
shows that the course environment runs on your laptop. Every laptop prints the same number for the
same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L1b check-in on Canvas.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # check the session code; checkin_case stops with a message for a code such as the placeholder 0 -
    checkin_case(session_code, 1)

    # draw 10,000 standard normal numbers from the generator seeded with the code, and average them -
    draws = randn(Xoshiro(session_code), 10_000)
    return round(mean(draws); digits = 3)
end

end
