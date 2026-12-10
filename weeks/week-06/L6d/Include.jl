# =============================================================================
# CHEME 5820 | L6d local setup
# =============================================================================
# The first cell of the L6d lab runs this file. The file has three sections,
# in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap, this lab's check-in source, and the
#              training function in src/Compute.jl
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L6D_ROOT)
    const L6D_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L6dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: build, sample, and MySimpleBoltzmannMachineModel
#
# Standard library:
using LinearAlgebra     # diag, diagm, dot, and norm, for the weights and the energy
using Statistics        # mean, for the averages in the training function
#
# Packages:
using DataFrames        # the tables of states, energies, and probabilities
using Plots             # the plot of the training history
using PrettyTables      # pretty_table for those tables
using StatsBase         # ordinalrank, to rank the states by probability
#
# This lab's own source, included in section 2:
using .L6dCheckIn       # checkin_number(session_code), from src/CheckIn.jl

# This lab's training function, learn(...), which the lab's Task 3 calls. The file needs the packages
# above and defines functions only, so including it again is harmless.
include(joinpath(@__DIR__, "src", "Compute.jl"))
