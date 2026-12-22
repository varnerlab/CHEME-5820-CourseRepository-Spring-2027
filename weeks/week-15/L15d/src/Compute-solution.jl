# Reference functions for L15d. The setup cell leaves this module in place -
const L15D_REFERENCE_SOLUTION = true

module L15dDecisions

using Statistics

"""
    peak_band(peak)

Return the ordered level 1 to 4 of a nonnegative peak deviation in K.
The first three bands include their upper endpoints at 0.3, 0.6 and 1.2 K.
"""
function peak_band(peak)

    # Each strictly exceeded boundary raises the level by one -
    return 1 + count(limit -> peak > limit, (0.3, 0.6, 1.2))
end

"""
    labels(peak, saturated)

Return the three correct option indices for a batch. The peak is the largest
absolute temperature deviation in K after heat-up. Saturation means that the
valve reached full cooling in that period. A batch within tolerance is holding.
"""
function labels(peak, saturated)

    # The first option of the Noul means the batch held the tolerance -
    held = peak <= 0.6
    noul = held ? 1 : 2

    # Assign one operating class, checking the tolerance before the valve -
    choice = if held

        # A batch within tolerance is holding -
        3
    elseif saturated

        # Full cooling during a failed batch marks a cooling limitation -
        1
    else

        # The other failures receive the feed-limited label -
        2
    end
    return [noul, choice, peak_band(peak)]
end

"""
    calibration_error(P, truth; bins = 10)

Return the expected calibration error for the most likely option. Columns of P
are probability vectors. The integer vector truth gives one correct row per
column. Use equal-width bins with the right endpoint included.
"""
function calibration_error(P, truth; bins = 10)

    # A prediction of probability one belongs in the last bin -
    confidence = vec(maximum(P; dims = 1))
    group = max.(1, ceil.(Int, bins .* confidence))
    correct = [argmax(P[:, i]) == truth[i] for i ∈ eachindex(truth)]

    # Weight each occupied bin by its fraction of the test batches -
    error = 0.0
    for b ∈ 1:bins

        # An empty bin contributes zero -
        ids = findall(==(b), group)
        isempty(ids) && continue
        gap = abs(mean(correct[ids]) - mean(confidence[ids]))
        error += length(ids) * gap / length(truth)
    end
    return error
end

end
