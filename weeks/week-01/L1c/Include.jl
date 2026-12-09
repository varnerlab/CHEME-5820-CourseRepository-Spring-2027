# =============================================================================
# CHEME 5820 | L1c local setup
# =============================================================================
# The first cell of the L1c example notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and create the output folders
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L1C_ROOT)
    const L1C_ROOT = @__DIR__
    const _PATH_TO_TMP = joinpath(L1C_ROOT, "tmp")       # the cluster(...) iteration files
    const _PATH_TO_FRAMES = joinpath(L1C_ROOT, "frames") # the plot of each iteration
end

# A downloaded bundle has no empty folders, so create the output folders here -
mkpath(_PATH_TO_TMP)
mkpath(_PATH_TO_FRAMES)


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the dataset, build, and cluster
#
# Standard library:
using Random            # Random.seed!, so that every laptop starts K-means from the same centroids
#
# Packages:
using Clustering        # kmeans, assignments, and clustering_quality for the silhouette and CHI scores
using Colors            # RGB and colorant for the cluster colors
using DataFrames        # the customer table: transform!, nrow, DataFrame
using JLD2              # load, to read the saved iteration files in tmp
using Plots             # scatter plots of the clusters, and savefig for the frames
using PrettyTables      # pretty_table for the cluster members and centroids
using ProgressMeter     # @showprogress while the frames render
