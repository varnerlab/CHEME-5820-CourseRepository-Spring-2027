# Reference functions for L16b. The setup cell leaves this module in place -
const L16B_REFERENCE_SOLUTION = true

module L16bPlanning

using Statistics

"""
    schedule(prefix, on, rate)

Append sixteen ten-minute blocks to the first forty rates in prefix.
The pump delivers rate (kg/s) in exactly nine blocks and zero in the rest.
Reject an invalid length or a pattern that changes the charge.
"""
function schedule(prefix, on, rate)

    # Keep the first forty minutes and the nine remaining pump intervals fixed in length -
    length(prefix) == 40 || throw(ArgumentError("Supply the first forty rates."))
    length(on) == 16 || throw(ArgumentError("Supply sixteen pump settings."))
    all(x -> x in (0, 1), on) && sum(on) == 9 || throw(ArgumentError("Turn the pump on in nine blocks."))

    # Repeat each block rate once per minute -
    return vcat(prefix, repeat(rate .* on; inner = 10))
end

"""
    early_mass(mass, feed)

Return the mean cumulative monomer consumption (kg) at the eight
endpoints from minute 60 to minute 200. Each estimate in mass is the
new polymer formed since time zero. Bound it by zero and the monomer
delivered by that endpoint.

The feed has one rate in kg/s per minute. Use the smallest estimate from
each endpoint onward to keep cumulative consumption nondecreasing.
"""
function early_mass(mass, feed)

    # The reactor starts with no monomer and the pump holds each rate for 60 s -
    delivered = 60 .* cumsum(feed)[60:20:200] # kg at the eight forecast times

    # A later estimate below an earlier one limits how much we credit at the earlier time -
    bounded = clamp.(mass, 0, delivered)
    conservative = reverse(accumulate(min, reverse(bounded))) # running minimum from the end
    return mean(conservative)
end

"""
    select_plan(scores, peaks, tolerance)

Return the index of the highest score among schedules with peak ≤ tolerance.
Use the first in a tie. Raise an ArgumentError if no candidate qualifies.
"""
function select_plan(scores, peaks, tolerance)

    # Keep the indices in the original list of schedules -
    feasible = findall(<=(tolerance), peaks)
    isempty(feasible) && throw(ArgumentError("No schedule meets the predicted tolerance."))

    # Convert the winning position in the shorter list to the original index -
    return feasible[argmax(scores[feasible])]
end

end
