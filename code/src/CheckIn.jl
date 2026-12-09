# ================================================================================================ #
# CheckIn.jl
#
# The lab check-in. Each lab ends with a cell that asks for the session code, the four-digit number
# the instructor writes on the board during the lab. The lab's own checkin_number(...) function uses
# checkin_case(...) to pick one case of the lab's data from that code, and prints one value of that
# case. Students type the value into the lab's Canvas check-in, which opens with the same session code.
#
# Functions in this file:
#   checkin_case(...)   the case of a lab's data that a session code picks
# ================================================================================================ #

"""
    checkin_case(session_code::Integer, number_of_cases::Integer) -> Int

Pick one case of a lab's data from the session code on the board. The case is
`mod(7919 * session_code, number_of_cases) + 1`. The multiplier `7919` is a prime number, so that
neighboring session codes, for example `4821` and `4822`, pick cases far apart in the data.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.
- `number_of_cases::Integer`: the number of cases (rows, images, or samples) in the lab's data.

### Returns
- `Int`: the index of the picked case, from `1` to `number_of_cases`.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder
  `0`, or when `number_of_cases` is less than `1`.

### Example
```julia
checkin_case(4821, 10) # case 10 of 10
```
"""
function checkin_case(session_code::Integer, number_of_cases::Integer)::Int

    # check the session code first: a student who leaves the placeholder 0 gets this message -
    if session_code < 1000 || session_code > 9999
        throw(ArgumentError("The session code is the four-digit number on the board, from 1000 to 9999."))
    end

    # the data must have at least one case -
    if number_of_cases < 1
        throw(ArgumentError("The number of cases must be at least 1."))
    end

    # pick the case -
    return mod(7919 * session_code, number_of_cases) + 1
end
