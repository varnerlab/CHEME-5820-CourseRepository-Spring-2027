# =============================================================================
# CHEME 5820 | L4c local setup
# =============================================================================
# The first cell of the L4c example notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L4C_ROOT)
    const L4C_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: build, classify, and confusion for KNN
#
# Standard library:
using LinearAlgebra     # norm and eigvals, for the RBF kernel and the check of the kernel matrix
using Random            # seed! and randperm, for the random points and the random split
#
# Packages:
using Colors            # RGB and colorant, for the colors of the two labels
using Plots             # the scatter plots of the data, the misses, and a neighborhood
