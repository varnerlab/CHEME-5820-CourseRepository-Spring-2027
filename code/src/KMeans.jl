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

"""
    cluster_with_restarts(data::Array{<:Number,2}, K::Int; number_of_restarts::Int = 10,
        maxiter::Int = 1000, ϵ::Float64 = 1e-6, d = Euclidean()) -> NamedTuple

Run naive K-means from several starts and keep the run with the lowest energy. Each start places
the `K` centroids on `K` different rows of `data`, drawn at random, so that no cluster starts empty.
The energy of a run is the sum, over all points, of the squared distance `d(point, centroid)^2` to
the centroid of the point's cluster. Call `Random.seed!(...)` first to get the same result on every
laptop.

### Arguments
- `data::Array{<:Number,2}`: the data matrix, one point per row.
- `K::Int`: the number of clusters, from `1` to the number of rows.
- `number_of_restarts::Int = 10`: the number of K-means runs, at least `1`.
- `maxiter::Int = 1000`: the maximum number of iterations of each run.
- `ϵ::Float64 = 1e-6`: the tolerance of each run (see `cluster(...)`).
- `d = Euclidean()`: the distance function, called as `d(a, b)`.

### Returns
- `NamedTuple`: `assignments` (the cluster of each point), `centroids` (a `Dict` from cluster number
  to centroid), and `energy` (the energy of the kept run).

### Throws
- `ArgumentError`: when `K` is outside `1` to the number of rows, `number_of_restarts` is below `1`, or
  `data` has a `NaN` or `Inf` entry.

### Example
```julia
Random.seed!(1234); # the starts are drawn at random
result = cluster_with_restarts(X, 3);
result.assignments # the cluster of each row of X
```
"""
function cluster_with_restarts(data::Array{<:Number,2}, K::Int; number_of_restarts::Int = 10,
    maxiter::Int = 1000, ϵ::Float64 = 1e-6, d = Euclidean())::NamedTuple

    # check the arguments -
    (number_of_points, dimension) = size(data);
    if K < 1 || K > number_of_points
        throw(ArgumentError("K must be from 1 to the number of rows of data ($(number_of_points)); got $(K)"));
    end
    if number_of_restarts < 1
        throw(ArgumentError("number_of_restarts must be at least 1; got $(number_of_restarts)"));
    end
    for value ∈ data
        if isfinite(value) == false
            throw(ArgumentError("data must have finite entries; found $(value)"));
        end
    end

    # initialize -
    best_result = nothing;
    best_energy = Inf;

    # run K-means from each start, and keep the run with the lowest energy -
    for restart ∈ 1:number_of_restarts

        # build a model, then move its centroids onto K different rows of the data -
        model = build(MyNaiveKMeansClusteringAlgorithm, (K = K, maxiter = maxiter, dimension = dimension,
            number_of_points = number_of_points, ϵ = ϵ, scale_factor = 1.0));
        rows = random_order(number_of_points)[1:K]; # K different rows, drawn at random
        for k ∈ 1:K
            model.centroids[k] = Float64.(data[rows[k], :]);
        end

        # run K-means, then compute the energy of the result -
        result = cluster(data, model; d = d);
        energy = 0.0;
        for i ∈ 1:number_of_points
            centroid = result.centroids[result.assignments[i]];
            energy += d(data[i, :], centroid)^2;
        end

        # keep this run when its energy is the lowest so far -
        if energy < best_energy
            best_energy = energy;
            best_result = result;
        end
    end

    return (assignments = best_result.assignments, centroids = best_result.centroids, energy = best_energy);
end
# --- PUBLIC API ABOVE HERE --------------------------------------------------------------------------------------- #
