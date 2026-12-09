# =============================================================================
# CHEME 5820 | L4d local setup
# =============================================================================
# The first cell of the L4d lab notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L4D_ROOT)
    const L4D_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L4dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the QSAR dataset, build, classify, and confusion
#
# Standard library:
using LinearAlgebra     # norm and eigvals, for the RBF kernel and the check of the kernel matrix
using Random            # seed! and randperm, for the random split of the chemicals
#
# Packages:
using DataFrames        # the chemical table and the tables of sweep results
using PrettyTables      # pretty_table for the tables of sweep results
#
# This lab's own source, included in section 2:
using .L4dCheckIn       # checkin_number(session_code), from src/CheckIn.jl
