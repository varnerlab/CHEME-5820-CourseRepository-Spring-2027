# Complete the TODO steps in each function. Save this file and rerun the setup cell.

module L14dLoss

using Statistics, LinearAlgebra

"""
    prediction_loss(prediction, target)

Return the mean squared Euclidean distance between matching embedding columns.
Both matrices have one column per batch and one row per coordinate.
"""
function prediction_loss(prediction, target)

    # TODO 1. Subtract the target columns from the predictions.
    # TODO 2. Return the sum of squared entries divided by the number of columns.
    throw(ErrorException("Complete the TODO steps in prediction_loss in src/Compute.jl."))
end

"""
    variance_penalty(C)

Return the mean shortfall of the coordinate standard deviations below one.
C is the sample covariance matrix. Add 0.0001 before taking the square root.
"""
function variance_penalty(C)

    # TODO 1. Take the square root of each diagonal entry plus 1f-4.
    # TODO 2. Average the positive parts of one minus each standard deviation.
    throw(ErrorException("Complete the TODO steps in variance_penalty in src/Compute.jl."))
end

"""
    covariance_penalty(C)

Return the sum of squared off-diagonal sample covariances per coordinate.
C is the square covariance matrix of the embedding.
"""
function covariance_penalty(C)

    # TODO 1. Subtract the sum of squared diagonal entries from the sum over all entries.
    # TODO 2. Divide by the number of coordinates.
    throw(ErrorException("Complete the TODO steps in covariance_penalty in src/Compute.jl."))
end

end
