# ------------------------------------------------------------------------------------------------ #
# KMeans.jl
#
# The naive K-means (Lloyd's) clustering algorithm of CHEME 5820 week 1 (the L1c lecture and
# example, and the L1d lab) and week 2 (the L2a example). The model type,
# MyNaiveKMeansClusteringAlgorithm, is defined in Types.jl, and its build(...) method in Factory.jl.
#
# Public functions:
#   cluster(data, algorithm; d, verbose, tmpdir)   groups the rows of a data matrix into K clusters
#
# Private functions:
#   _cluster(...)                                  the K-means loop
#
# The build(...) method draws the random starting centroids; this file draws no random numbers.
# ------------------------------------------------------------------------------------------------ #

# --- PRIVATE API BELOW HERE -------------------------------------------------------------------------------------- #
"""
    _cluster(data::Array{<:Number,2}, algorithm::MyNaiveKMeansClusteringAlgorithm;
        d = Euclidean(), verbose::Bool = false, tmpdir::String = ".") -> NamedTuple

Run the naive K-means loop. Each iteration assigns every data point to its nearest centroid, then
moves each centroid to the mean of the points assigned to it. A cluster with no points keeps its
centroid. The loop stops when the distance `d` between the old and the new assignment vectors is at
most `algorithm.ϵ`, or after `algorithm.maxiter` iterations.

### Arguments
- `data::Array{<:Number,2}`: the data matrix, one point per row.
- `algorithm::MyNaiveKMeansClusteringAlgorithm`: the model, with its starting assignments and
  centroids. The loop updates the model's fields in place.
- `d = Euclidean()`: the distance function, called as `d(a, b)`.
- `verbose::Bool = false`: `true` to save the assignments and centroids of each iteration to the
  file `data-<iteration>.jld2` in `tmpdir`, so that a notebook can animate the iterations.
- `tmpdir::String = "."`: the folder for those files.

### Returns
- `NamedTuple`: `assignments` (the cluster of each point), `centroids` (a `Dict` from cluster number
  to centroid), and `loopcount` (the number of iterations).
"""
function _cluster(data::Array{<:Number,2}, algorithm::MyNaiveKMeansClusteringAlgorithm;
    d = Euclidean(), verbose::Bool = false, tmpdir::String = ".")::NamedTuple

    # get the settings and the starting state from the model -
    K = algorithm.K;
    ϵ = algorithm.ϵ;
    maxiter = algorithm.maxiter;
    assignments = algorithm.assignments;
    centroids = algorithm.centroids;
    dimension = algorithm.dimension;
    number_of_points = algorithm.number_of_points;
    loopcount = 1; # the number of iterations so far
    distance_to_centroid = zeros(Float64, K);

    # iterate until the assignments stop changing, or until maxiter -
    has_converged = false;
    while has_converged == false

        # keep a copy of the assignments from the previous iteration -
        old_assignments = copy(assignments);

        # in verbose mode, save this iteration to disk -
        if verbose == true
            path_to_save_file = joinpath(tmpdir, "data-$(loopcount).jld2");
            save(path_to_save_file, Dict("assignments" => old_assignments, "centroids" => copy(centroids),
                "loopcount" => loopcount));
        end

        # step 1: assign each data point to the nearest centroid -
        for i ∈ 1:number_of_points
            for k ∈ 1:K
                distance_to_centroid[k] = d(data[i, :], centroids[k]);
            end
            assignments[i] = argmin(distance_to_centroid);
        end

        # step 2: move each centroid to the mean of its points -
        for k ∈ 1:K
            index_cluster_k = findall(x -> x == k, assignments); # the points assigned to cluster k
            if isempty(index_cluster_k) == false
                for j ∈ 1:dimension
                    centroids[k][j] = mean(data[index_cluster_k, j]);
                end
            end
        end

        # stop after maxiter iterations, or when the assignments have stopped changing -
        if loopcount > maxiter || d(old_assignments, assignments) ≤ ϵ
            has_converged = true;
        else
            loopcount += 1;
        end
    end

    # return the assignments, the centroids, and the number of iterations -
    return (assignments = algorithm.assignments, centroids = algorithm.centroids, loopcount = loopcount);
end
# --- PRIVATE API ABOVE HERE -------------------------------------------------------------------------------------- #

# --- PUBLIC API BELOW HERE --------------------------------------------------------------------------------------- #
"""
    cluster(data::Array{<:Number,2}, algorithm::T; d = Euclidean(), verbose::Bool = false,
        tmpdir::String = ".") where T <: MyAbstractUnsupervisedClusteringAlgorithm -> NamedTuple

Group the rows of a data matrix into clusters. This function passes its arguments to the private
`_cluster(...)` method for the type of `algorithm`; the one method is naive K-means.

### Arguments
- `data::Array{<:Number,2}`: the data matrix, one point per row.
- `algorithm::T`: the clustering model, built with `build(...)`.
- `d = Euclidean()`: the distance function, called as `d(a, b)`.
- `verbose::Bool = false`: `true` to save each iteration to a `.jld2` file in `tmpdir`.
- `tmpdir::String = "."`: the folder for those files.

### Returns
- `NamedTuple`: `assignments`, `centroids`, and `loopcount`.

### Example
```julia
Random.seed!(1234); # the build draws random starting centroids
model = build(MyNaiveKMeansClusteringAlgorithm, (maxiter = 100, dimension = 2,
    number_of_points = size(X, 1), K = 3, ϵ = 1e-3, scale_factor = 1.0));
result = cluster(X, model);
result.assignments # the cluster of each row of X
```
"""
function cluster(data::Array{<:Number,2}, algorithm::T; d = Euclidean(), verbose::Bool = false,
    tmpdir::String = ".")::NamedTuple where T <: MyAbstractUnsupervisedClusteringAlgorithm

    # call the _cluster(...) method for the type of algorithm -
    return _cluster(data, algorithm; d = d, verbose = verbose, tmpdir = tmpdir);
end
# --- PUBLIC API ABOVE HERE --------------------------------------------------------------------------------------- #
