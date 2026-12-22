# =============================================================================
# CHEME 5820 | L16a local setup
# =============================================================================
# The first code cell of the L16a example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the
#              functions in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L16A_ROOT)
    const L16A_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the trained model, tank-world-model.jld2
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: random_order, for the training functions
#
# Standard library:
using LinearAlgebra     # diag, for the penalties of the training loss
using Random            # Xoshiro, for the seeded random numbers
using Statistics        # mean and std
using Test              # @testset and @test, for the checks
#
# Packages:
using DataFrames        # the tables of results
using Flux              # loadmodel!, to load the trained weights
using JLD2              # load, for the trained model
using Plots             # the plans and the temperatures
using PrettyTables      # pretty_table
#
# This meeting's own source:
include(joinpath(@__DIR__, "src", "HeatedTank.jl")) # the tank and its sensors

# This file defines types, so the guard skips the file on a rerun -
if !isdefined(@__MODULE__, :MyJEPA)
    include(joinpath(@__DIR__, "src", "JEPA.jl")) # the JEPA, the autoencoder, and their training
end
include(joinpath(@__DIR__, "src", "Planner.jl")) # the planner
