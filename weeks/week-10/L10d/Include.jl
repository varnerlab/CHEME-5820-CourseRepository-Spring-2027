# =============================================================================
# CHEME 5820 | L10d local setup
# =============================================================================
# The first cell of the L10d lab notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data folder
#   2. CODE    load the root bootstrap and the check-in number
#   3. IMPORTS every `using` for this meeting, in one block, then the training
#              function in src/Training.jl, then seed the random number
#              generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L10D_ROOT)
    const L10D_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the faces, their subjects, and the trained autoencoder
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# The check-in number:
if !isdefined(@__MODULE__, :L10dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using LinearAlgebra     # svd, for the PCA projection
using Random            # seed! and shuffle, for the mini-batches
using Statistics        # mean, for the mean face and the errors
#
# Packages:
using Colors            # Gray, to show the faces
using CSV               # read, to load the faces and their subjects
using DataFrames        # the faces and their subjects, as read from the CSV files
using Flux              # Chain, Dense, Adam, and the training functions
using JLD2              # jldopen and jldsave, for the trained autoencoder
using Plots             # the faces and the loss curve
#
# This lab's own source, included in section 2:
using .L10dCheckIn      # checkin_number(session_code), from src/CheckIn.jl

# The training function for the smaller code of Task 1. The file defines functions only, so
# including it again is harmless.
include(joinpath(@__DIR__, "src", "Training.jl"))

# Seed the random number generator, so that every laptop trains the same networks:
Random.seed!(1234);
