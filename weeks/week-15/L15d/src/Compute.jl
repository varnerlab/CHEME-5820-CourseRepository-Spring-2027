# Complete the TODO steps in each function. Save this file and rerun the setup cell.

module L15dDecisions

using Statistics

"""
    peak_band(peak)

Return the ordered level 1 to 4 of a nonnegative peak deviation in K.
The first three bands include their upper endpoints at 0.3, 0.6 and 1.2 K.
"""
function peak_band(peak)

    # TODO 1. Count the boundaries 0.3, 0.6 and 1.2 K strictly below the peak.
    # TODO 2. Return one plus the count.
    throw(ErrorException("Complete the TODO steps in peak_band in src/Compute.jl."))
end

"""
    labels(peak, saturated)

Return the three correct option indices for a batch. The peak is the largest
absolute temperature deviation in K after heat-up. Saturation means that the
valve reached full cooling in that period. A batch within tolerance is holding.
"""
function labels(peak, saturated)

    # TODO 1. Set the Noul to 1 at or below 0.6 K and 2 otherwise.
    # TODO 2. Assign Choice 3 to a holding batch. For a failure use 1 at full cooling and 2 otherwise.
    # TODO 3. Return a vector of the Noul, Choice and peak band.
    throw(ErrorException("Complete the TODO steps in labels in src/Compute.jl."))
end

"""
    calibration_error(P, truth; bins = 10)

Return the expected calibration error for the most likely option. Columns of P
are probability vectors. The integer vector truth gives one correct row per
column. Use equal-width bins with the right endpoint included.
"""
function calibration_error(P, truth; bins = 10)

    # TODO 1. Find the winning row and its probability in each column. Compare the winners with truth.
    # TODO 2. Multiply confidence by bins and round up to a bin number, with a minimum of one.
    # TODO 3. For each occupied bin, take the absolute gap between accuracy and mean confidence.
    # TODO 4. Return the average gap weighted by the fraction of observations in each bin.
    throw(ErrorException("Complete the TODO steps in calibration_error in src/Compute.jl."))
end

end
