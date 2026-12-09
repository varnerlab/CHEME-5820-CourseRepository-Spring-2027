# =============================================================================
# CHEME 5820 | L2d local setup
# =============================================================================
# The first cell of each L2d lab notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap and this lab's source files
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L2D_ROOT)
    const L2D_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L2dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the dataset and confusion
#
# Standard library:
using LinearAlgebra     # svd, Diagonal, and norm for the SVD-based LDA direction
using Statistics        # mean and std for the z-score scaling and the class means
#
# Packages:
using DataFrames        # the patient table: transform!, ByRow, names, DataFrame
using Plots             # the histogram and the scatter plot of the LDA scores
using PrettyTables      # pretty_table for the table of LDA weights
#
# This lab's own source, included in section 2:
using .L2dCheckIn       # checkin_number(session_code), from src/CheckIn.jl
