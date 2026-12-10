module L13bCheckIn

using VLDataScienceMachineLearningPackage: checkin_case

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L13b check-in number: the sum of the Unicode code points of the characters in one line
of the Tiny Shakespeare corpus `data/input.txt`. The function skips the empty lines, so that every
line it can pick gives a nonzero sum. The session code picks the line with
`checkin_case(session_code, N)`, where `N` is the number of nonempty lines, so every laptop prints
the same number for the same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L13b check-in on Canvas.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # read the nonempty lines of the corpus -
    path = joinpath(@__DIR__, "..", "data", "input.txt")
    lines = String[]
    for line in readlines(path)
        if !isempty(line)
            push!(lines, line)
        end
    end

    # pick one line with the session code, and add up the code points of its characters -
    line = lines[checkin_case(session_code, length(lines))]
    total = 0
    for c in line
        total += Int(c)
    end
    return Float64(total)
end

end
