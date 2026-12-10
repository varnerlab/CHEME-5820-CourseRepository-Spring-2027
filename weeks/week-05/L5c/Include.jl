# =============================================================================
# CHEME 5820 | L5c local setup
# =============================================================================
# The first cell of the L5c example and of the L5c convergence verification
# notebook runs this file. The file has three sections, in the same form as
# weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then this
#              meeting's own source, which needs those packages
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L5C_ROOT)
    const L5C_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the uncorrelated image dataset, build, and recover
#
# Standard library:
using LinearAlgebra     # diagind, to set the diagonal of the Hebbian weight matrix to zero
using Printf            # @printf, for the tables of the convergence verification
using Random            # MersenneTwister and randperm, for the random memories and the corrupted cues
#
# Packages:
using Distances         # hamming, the number of pixels that differ between two images
using Images            # Gray, to show a state vector as a black-and-white image
using Plots             # the plot of the network energy at each step
#
# This meeting's own source: the convergence verification calls these functions.
# The file defines functions only, so including it again is harmless.
include(joinpath(@__DIR__, "src", "Proof.jl")) # hebbian_weights, energy, corrupt_pattern, async_retrieve, recall_success_rate
