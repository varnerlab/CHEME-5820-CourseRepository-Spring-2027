# =============================================================================
# CHEME 5820 | L1d local setup
# =============================================================================
# The first cell of each L1d lab notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and create the output folder
#   2. CODE    load the root bootstrap and this lab's source files
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L1D_ROOT)
    const L1D_ROOT = @__DIR__
    const _PATH_TO_TMP = joinpath(L1D_ROOT, "tmp") # the cluster(...) iteration files
end

# A downloaded bundle has no empty folders, so create the output folder here -
mkpath(_PATH_TO_TMP)


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L1dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the dataset, build, and cluster
#
# Standard library:
using Random            # Random.seed!, so that every laptop starts K-means from the same centroids
using Statistics        # mean and std for the z-score scaling
#
# Packages:
using DataFrames        # the patient table: transform!, nrow, DataFrame
using Distances         # Euclidean, the distance in configurationenergy(...)
using JLD2              # load, to read the saved iteration files in tmp
using Plots             # the plot of the configuration energy
using PrettyTables      # pretty_table for the cluster fractions, members, and centroids
#
# This lab's own source, included in section 2:
using .L1dCheckIn       # checkin_number(session_code), from src/CheckIn.jl
