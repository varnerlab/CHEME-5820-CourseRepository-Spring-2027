# Complete the TODO steps in each function. Save this file and rerun the setup cell.

module L14bContrast

using LinearAlgebra, Statistics, NNlib

"""
    infonce_loss(Z, partners, τ)

Return the mean negative log probability of the paired column at temperature τ > 0.
Both matrices contain unit vectors. Column i of partners matches column i of Z.
"""
function infonce_loss(Z, partners, τ)

    # TODO 1. Divide the matrix of partner-to-anchor dot products by τ.
    # TODO 2. Apply logsoftmax down each column (dims = 1).
    # TODO 3. Return the negative mean of the diagonal. Use operations Flux can differentiate.
    throw(ErrorException("Complete the TODO steps in infonce_loss in src/Compute.jl."))
end

"""
    mean_similarity(Z)

Return the mean cosine between distinct columns of Z, assuming at least two unit vectors.
"""
function mean_similarity(Z)

    # TODO 1. Form the Gram matrix of the columns.
    # TODO 2. Subtract its trace from its sum. Divide by the number of ordered pairs of distinct columns.
    throw(ErrorException("Complete the TODO steps in mean_similarity in src/Compute.jl."))
end

"""
    linear_probe(X, y, test)

Fit an affine least-squares predictor to training features X (one column per
batch) and labels y (one value per batch). Return predictions for the columns
of test in the units of y. Assume independent feature rows and an intercept.
"""
function linear_probe(X, y, test)

    # TODO 1. Transpose X and append a column of ones for the intercept.
    # TODO 2. Solve the least-squares problem with the backslash operator.
    # TODO 3. Apply the slopes to test and add the fitted intercept. Return a vector.
    throw(ErrorException("Complete the TODO steps in linear_probe in src/Compute.jl."))
end

end
