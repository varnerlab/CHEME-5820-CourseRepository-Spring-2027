# =============================================================================
# CHEME 5820 | L14c local setup
# =============================================================================
# The first code cell of the L14c example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the
#              functions in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L14C_ROOT)
    const L14C_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: random_order, for the mini-batches
#
# Standard library:
using LinearAlgebra     # diag, for the penalties
using Random            # Xoshiro, for the seeded random numbers
using Statistics        # mean and std
using Test              # @testset and @test, for the checks
#
# Packages:
using DataFrames        # the tables of results
using Flux              # Chain, Dense, Adam, and the training functions
using Plots             # the sensor readings and the forecasts
using PrettyTables      # pretty_table
#
# This meeting's own source:
include(joinpath(@__DIR__, "src", "HeatedTank.jl")) # the tank and its sensors

# This file defines types, so the guard skips the file on a rerun -
if !isdefined(@__MODULE__, :MyJEPA)
    include(joinpath(@__DIR__, "src", "JEPA.jl")) # the JEPA, the autoencoder, and their training
end
