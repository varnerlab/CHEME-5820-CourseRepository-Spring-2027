# =============================================================================
# CHEME 5820 | L15a local setup
# =============================================================================
# The first code cell of the L15a example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the graph
#              convolution code and the graph drawing in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L15A_ROOT)
    const L15A_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using LinearAlgebra     # I, eigvals, Symmetric, svd, norm, and dot, for the propagation matrix and the embeddings
using Random            # seed!, for the random layer weights
using Statistics        # mean and std, for the PCA and the cosine similarities
#
# Packages:
using DataFrames        # DataFrame, for the depth sweep table
using Graphs            # smallgraph, nv, edges, src, and dst, for the Karate Club graph
using NetworkLayout     # spring, to place the nodes of a graph drawing
using Plots             # the graph drawing, the heatmaps, and the PCA and sweep plots
using PrettyTables      # pretty_table, to print the depth sweep table

# Seed the random number generator, so that every laptop draws the same random numbers:
Random.seed!(42);

# The layer type is defined once, so the guard skips the type file on a rerun;
# the other files define functions only, so including them again is harmless -
if !isdefined(@__MODULE__, :MyGCNLayer)
    include(joinpath(@__DIR__, "src", "Types.jl"))
end
include(joinpath(@__DIR__, "src", "Factory.jl"))
include(joinpath(@__DIR__, "src", "Compute.jl"))
include(joinpath(@__DIR__, "src", "Drawing.jl"))
