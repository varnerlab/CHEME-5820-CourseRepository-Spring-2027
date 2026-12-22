# Reference functions for L14b. The setup cell leaves this module in place -
const L14B_REFERENCE_SOLUTION = true

module L14bContrast

using LinearAlgebra, Statistics, NNlib

"""
    infonce_loss(Z, partners, τ)

Return the mean negative log probability of the paired column at temperature τ > 0.
Both matrices contain unit vectors. Column i of partners matches column i of Z.
"""
function infonce_loss(Z, partners, τ)

    # Compare each anchor column with all the candidate rows -
    scores = (transpose(partners) * Z) ./ τ
    logp = logsoftmax(scores; dims = 1)

    # Only the diagonal pairs come from the same window -
    return -mean(diag(logp))
end

"""
    mean_similarity(Z)

Return the mean cosine between distinct columns of Z, assuming at least two unit vectors.
"""
function mean_similarity(Z)

    # Remove each column's similarity with itself before averaging -
    n = size(Z, 2)
    G = transpose(Z) * Z
    return (sum(G) - tr(G)) / (n * (n - 1)) # count both orders of each pair
end

"""
    linear_probe(X, y, test)

Fit an affine least-squares predictor to training features X (one column per
batch) and labels y (one value per batch). Return predictions for the columns
of test in the units of y. Assume independent feature rows and an intercept.
"""
function linear_probe(X, y, test)

    # Add a column of ones to estimate the intercept with the slopes -
    design = hcat(transpose(X), ones(size(X, 2)))
    weights = design \ y

    # Use the training weights for the held-out batches -
    return transpose(test) * weights[1:end-1] .+ weights[end] # last coefficient is the intercept
end

end
