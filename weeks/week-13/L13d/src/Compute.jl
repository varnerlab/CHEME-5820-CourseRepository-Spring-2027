# Complete the TODO steps in each function. Save this file and rerun the setup cell.

module L13dMemory

"""
    discrete_mode(α, ω, s)

Return the complex multiplier of one mode for a single sample.
The log decay rate α, angular frequency ω and log step s use the model's time scale.
"""
function discrete_mode(α, ω, s)

    # TODO 1. Recover the real part from α. Use ω for the imaginary part.
    # TODO 2. Exponentiate s to get the step, then return the exponential of the step times the eigenvalue.
    throw(ErrorException("Complete the TODO steps in discrete_mode in src/Compute.jl."))
end

"""
    half_life(a, minutes)

Return the minutes for a contribution to halve in magnitude. The complex multiplier
a must satisfy 0 < abs(a) < 1. The sample spacing in minutes must be positive.
"""
function half_life(a, minutes)

    # TODO 1. Throw an ArgumentError unless 0 < abs(a) < 1 and minutes > 0.
    # TODO 2. Solve abs(a)^n = 1/2 for n with logarithms.
    # TODO 3. Return n times the number of minutes per sample.
    throw(ErrorException("Complete the TODO steps in half_life in src/Compute.jl."))
end

end
