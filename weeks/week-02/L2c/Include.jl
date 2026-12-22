# =============================================================================
# CHEME 5820 | L2c local setup
# =============================================================================
# The first cell of the L2c example notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L2C_ROOT)
    const L2C_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the banknote dataset
#
# Standard library:
using LinearAlgebra     # eigen, Symmetric, norm, dot, and isposdef for the scatter matrices and the weights
using Statistics        # mean and std, to standardize the features
using Test              # @test and @testset for the checks
#
# Packages:
using DataFrames        # the banknote table and the table of weights
using Plots             # the histograms of the scores
using PrettyTables      # pretty_table for the table of weights
