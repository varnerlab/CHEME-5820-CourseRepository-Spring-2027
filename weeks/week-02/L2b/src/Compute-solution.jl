# Reference solution for the L2b spectral clustering lab. Compare it with your own src/Compute.jl.
# The validation suite loads this file in place of src/Compute.jl.
const L2B_REFERENCE_SOLUTION = true # tells Include.jl to skip src/Compute.jl

module L2bSpectralClustering

using LinearAlgebra
using Statistics
using VLDataScienceMachineLearningPackage: cluster_with_restarts

"""
    gaussian_similarity(X::Matrix{Float64}, σ::Float64) -> Matrix{Float64}

Compute the weighted adjacency matrix of the fully connected similarity graph of the points in `X`.
Entry `(i, j)` is the Gaussian similarity `exp(-‖xᵢ - xⱼ‖² / (2σ²))` of points `i` and `j`, and the
diagonal is zero, because the graph has no edge from a point to itself.

### Arguments
- `X::Matrix{Float64}`: the data, one point per row.
- `σ::Float64`: the width of the Gaussian similarity, in the units of the features.

### Returns
- `Matrix{Float64}`: the symmetric `n × n` weighted adjacency matrix, where `n` is the number of points.
"""
function gaussian_similarity(X::Matrix{Float64}, σ::Float64)::Matrix{Float64}

    # initialize -
    n = size(X, 1); # number of points
    W = zeros(n, n); # weighted adjacency matrix, with a zero diagonal

    # compute the similarity of each pair of different points -
    for i ∈ 1:n
        for j ∈ 1:n
            if i != j
                squared_distance = sum((X[i, :] .- X[j, :]) .^ 2); # squared Euclidean distance
                W[i, j] = exp(-squared_distance / (2 * σ^2));
            end
        end
    end

    return W;
end

"""
    knn_graph(W::Matrix{Float64}, k::Int) -> Matrix{Float64}

Keep only the k-nearest-neighbor edges of the similarity graph `W`. Entry `(i, j)` keeps its weight
when point `j` is among the `k` points most similar to point `i` (the `k` largest entries of row `i`
of `W`), or when point `i` is among the `k` points most similar to point `j`. Every other entry is
zero, so the result is symmetric.

### Arguments
- `W::Matrix{Float64}`: the symmetric weighted adjacency matrix, with a zero diagonal.
- `k::Int`: the number of neighbors of each point, from `1` to `n - 1`.

### Returns
- `Matrix{Float64}`: the symmetric weighted adjacency matrix of the k-nearest-neighbor graph.
"""
function knn_graph(W::Matrix{Float64}, k::Int)::Matrix{Float64}

    # initialize -
    n = size(W, 1); # number of points
    is_neighbor = falses(n, n); # is_neighbor[i, j] is true when j is among the k neighbors of i
    G = zeros(n, n); # weighted adjacency matrix of the k-nearest-neighbor graph

    # find the k most similar points of each point -
    for i ∈ 1:n
        weights = copy(W[i, :]); # the similarity of point i to every point
        weights[i] = -Inf; # a point is never its own neighbor
        order = sortperm(weights, rev = true); # point indices, most similar first
        for position ∈ 1:k
            is_neighbor[i, order[position]] = true;
        end
    end

    # keep an edge when either point is a neighbor of the other -
    for i ∈ 1:n
        for j ∈ 1:n
            if is_neighbor[i, j] == true || is_neighbor[j, i] == true
                G[i, j] = W[i, j];
            end
        end
    end

    return G;
end

"""
    normalized_laplacian(W::Matrix{Float64}) -> Matrix{Float64}

Compute the normalized Laplacian `I - D^(-1/2) W D^(-1/2)` of the similarity graph `W`, where `D` is
the diagonal matrix of the degrees `dᵢ = Σⱼ wᵢⱼ`. Entry `(i, j)` is `δᵢⱼ - wᵢⱼ / sqrt(dᵢ dⱼ)`.

### Arguments
- `W::Matrix{Float64}`: the symmetric weighted adjacency matrix, with a zero diagonal.

### Returns
- `Matrix{Float64}`: the symmetric `n × n` normalized Laplacian.

### Throws
- `ArgumentError`: when a point has degree zero, because the formula then divides by zero.
"""
function normalized_laplacian(W::Matrix{Float64})::Matrix{Float64}

    # initialize -
    n = size(W, 1); # number of points
    degree = vec(sum(W, dims = 2)); # the degree of each point, the row sums of W
    L = zeros(n, n); # normalized Laplacian

    # check: every point needs a positive degree -
    if minimum(degree) <= 0.0
        throw(ArgumentError("a point has degree zero; increase the width σ or the neighbor count k"));
    end

    # compute each entry of the normalized Laplacian -
    for i ∈ 1:n
        for j ∈ 1:n
            L[i, j] = -W[i, j] / sqrt(degree[i] * degree[j]);
        end
        L[i, i] = L[i, i] + 1.0; # the identity matrix adds one on the diagonal
    end

    return L;
end

"""
    spectral_embedding(L::Matrix{Float64}, K::Int) -> Matrix{Float64}

Compute the spectral embedding of the points: the eigenvectors of the `K` smallest eigenvalues of
the normalized Laplacian `L`, placed as columns, with each row scaled to unit length.

### Arguments
- `L::Matrix{Float64}`: the symmetric normalized Laplacian.
- `K::Int`: the number of clusters, which is the number of eigenvectors to keep.

### Returns
- `Matrix{Float64}`: the `n × K` embedding, one unit-length row per point.
"""
function spectral_embedding(L::Matrix{Float64}, K::Int)::Matrix{Float64}

    # compute the eigenvectors, sorted by eigenvalue from smallest to largest -
    decomposition = eigen(Symmetric(L)); # Symmetric tells eigen(...) that L is symmetric
    U = decomposition.vectors[:, 1:K]; # the eigenvectors of the K smallest eigenvalues

    # scale each row to unit length -
    for i ∈ 1:size(U, 1)
        U[i, :] = U[i, :] / norm(U[i, :]);
    end

    return U;
end

"""
    spectral_clustering(X::Matrix{Float64}, σ::Float64, k::Int, K::Int) -> Vector{Int64}

Cluster the points in `X` with spectral clustering. The function builds the k-nearest-neighbor graph
with `gaussian_similarity(...)` and `knn_graph(...)`, computes the normalized Laplacian and the
spectral embedding, and clusters the rows of the embedding with `cluster_with_restarts(...)`.
This function is already complete; it calls your four functions.

### Arguments
- `X::Matrix{Float64}`: the data, one point per row.
- `σ::Float64`: the width of the Gaussian similarity.
- `k::Int`: the number of neighbors of each point.
- `K::Int`: the number of clusters.

### Returns
- `Vector{Int64}`: the cluster of each point, from `1` to `K`.

### Throws
- `ArgumentError`: when a row of the spectral embedding has length zero, which can happen when the
  graph has more than `K` connected components.
"""
function spectral_clustering(X::Matrix{Float64}, σ::Float64, k::Int, K::Int)::Vector{Int64}
    W = gaussian_similarity(X, σ); # fully connected similarity graph
    G = knn_graph(W, k); # keep the k-nearest-neighbor edges
    L = normalized_laplacian(G); # normalized Laplacian of the graph
    U = spectral_embedding(L, K); # one unit-length row per point

    # check: a row of length zero scales to NaN, which can happen when the graph has more than K connected components -
    for i ∈ 1:size(U, 1)
        if isfinite(U[i, 1]) == false
            throw(ArgumentError("row $(i) of the spectral embedding has length zero, which can happen when the graph has more than $(K) connected components; increase the neighbor count k or the width σ"));
        end
    end

    return cluster_with_restarts(U, K).assignments;
end

"""
    agreement(assignments::Vector{Int64}, labels::Vector{Int64}) -> Float64

Compute the fraction of points whose cluster matches their label, for two clusters named `1` and
`2`. The cluster names are arbitrary, so the function also tries the swapped names and returns the
larger fraction. This function is already complete.

### Arguments
- `assignments::Vector{Int64}`: the cluster of each point, `1` or `2`.
- `labels::Vector{Int64}`: the label of each point, `1` or `2`.

### Returns
- `Float64`: the fraction of matching points, from `0.5` to `1.0`.
"""
function agreement(assignments::Vector{Int64}, labels::Vector{Int64})::Float64
    same = mean(assignments .== labels); # fraction that match with the names as they are
    swapped = 1.0 - same; # with two clusters, swapping the names turns every match into a mismatch
    return max(same, swapped);
end

end # module
