# Reference functions for L13d. The setup cell leaves this module in place -
const L13D_REFERENCE_SOLUTION = true

module L13dMemory

"""
    discrete_mode(α, ω, s)

Return the complex multiplier of one mode for a single sample.
The log decay rate α, angular frequency ω and log step s use the model's time scale.
"""
function discrete_mode(α, ω, s)

    # Recover the stable continuous eigenvalue and the positive step -
    λ = -exp(α) + im * ω
    Δ = exp(s)

    # Propagate the unforced mode over one step -
    return exp(Δ * λ)
end

"""
    half_life(a, minutes)

Return the minutes for a contribution to halve in magnitude. The complex multiplier
a must satisfy 0 < abs(a) < 1. The sample spacing in minutes must be positive.
"""
function half_life(a, minutes)

    # Check that the mode decays and the clock advances -
    0 < abs(a) < 1 && minutes > 0 || throw(ArgumentError("Expected decay and a positive sample interval."))

    # Convert the number of samples to physical time -
    samples = log(0.5) / log(Float64(abs(a))) # take both logarithms in double precision
    return samples * minutes
end

end
