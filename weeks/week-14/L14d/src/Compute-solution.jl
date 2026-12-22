# Reference functions for L14d. The setup cell leaves this module in place -
const L14D_REFERENCE_SOLUTION = true

module L14dLoss

using Statistics, LinearAlgebra

"""
    prediction_loss(prediction, target)

Return the mean squared Euclidean distance between matching embedding columns.
Both matrices have one column per batch and one row per coordinate.
"""
function prediction_loss(prediction, target)

    # Average squared distances over batches -
    return sum(abs2, prediction .- target) / size(target, 2)
end

"""
    variance_penalty(C)

Return the mean shortfall of the coordinate standard deviations below one.
C is the sample covariance matrix. Add 0.0001 before taking the square root.
"""
function variance_penalty(C)

    # Smooth the square root at zero variance for differentiation -
    deviations = sqrt.(diag(C) .+ 1f-4)
    return mean(max.(0, 1 .- deviations))
end

"""
    covariance_penalty(C)

Return the sum of squared off-diagonal sample covariances per coordinate.
C is the square covariance matrix of the embedding.
"""
function covariance_penalty(C)

    # Subtract the squared variances, retaining both orders of each pair -
    return (sum(abs2, C) - sum(abs2, diag(C))) / size(C, 1)
end

end
