# =============================================================================
# CHEME 5820 | L2b local setup
# =============================================================================
# The first cell of the L2b lab notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data folder
#   2. CODE    load the root bootstrap and this lab's source files
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L2B_ROOT)
    const L2B_ROOT = @__DIR__
    const _PATH_TO_DATA = joinpath(L2B_ROOT, "data") # rings.csv and moons.csv
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# Your code, src/Compute.jl. This include has no guard of its own, so that rerunning the setup
# cell reloads your saved changes. The notebook calls each function with the module name in front,
# for example L2bSpectralClustering.knn_graph(...), so that every call uses the reloaded module.
# The validation suite loads src/Compute-solution.jl first, which defines L2B_REFERENCE_SOLUTION,
# and then this include is skipped.
if !isdefined(@__MODULE__, :L2B_REFERENCE_SOLUTION)
    include(joinpath(@__DIR__, "src", "Compute.jl"))
end

# The check-in number:
if !isdefined(@__MODULE__, :L2bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: cluster_with_restarts
#
# Standard library:
using LinearAlgebra     # eigvals, Symmetric, and norm for the eigenvalues and the embedding
using Random            # Random.seed!, so that every laptop draws the same K-means starts
using Statistics        # mean
using Test              # @testset and @test for the check cells
#
# Packages:
using CSV               # CSV.read, to load rings.csv and moons.csv
using DataFrames        # the data and result tables
using Plots             # the scatter plots of the data, the embedding, and the clusters
using PrettyTables      # pretty_table for the agreement tables
#
# This lab's own source, included in section 2:
using .L2bCheckIn       # checkin_number(session_code), from src/CheckIn.jl
