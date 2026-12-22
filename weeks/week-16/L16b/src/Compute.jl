# Complete the TODO steps in each function. Save this file and rerun the setup cell.

module L16bPlanning

using Statistics

"""
    schedule(prefix, on, rate)

Append sixteen ten-minute blocks to the first forty rates in prefix.
The pump delivers rate (kg/s) in exactly nine blocks and zero in the rest.
Reject an invalid length or a pattern that changes the charge.
"""
function schedule(prefix, on, rate)

    # TODO 1. Check for 40 rates and 16 binary settings. Throw an ArgumentError for invalid inputs.
    # TODO 2. Require exactly nine settings equal to one.
    # TODO 3. Multiply the settings by rate, repeat each value ten times and append the result to prefix.
    throw(ErrorException("Complete the TODO steps in schedule in src/Compute.jl."))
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

    # TODO 1. Compute the cumulative sum of the minute rates. Multiply by 60 seconds per minute.
    # TODO 2. Select the delivered masses at minutes 60, 80, ..., 200.
    # TODO 3. Clamp each estimate between zero and the corresponding delivered mass.
    # TODO 4. Working backward, take a running minimum. Return the mean of these eight values.
    throw(ErrorException("Complete the TODO steps in early_mass in src/Compute.jl."))
end

"""
    select_plan(scores, peaks, tolerance)

Return the index of the highest score among schedules with peak ≤ tolerance.
Use the first in a tie. Raise an ArgumentError if no candidate qualifies.
"""
function select_plan(scores, peaks, tolerance)

    # TODO 1. Find all indices where the peak is at most the tolerance.
    # TODO 2. Throw an ArgumentError when there are no such indices.
    # TODO 3. Return the original index of the largest feasible score, taking the first in a tie.
    throw(ErrorException("Complete the TODO steps in select_plan in src/Compute.jl."))
end

end
