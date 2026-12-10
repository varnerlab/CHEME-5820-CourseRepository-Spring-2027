# =============================================================================
# CHEME 5820 | L7b local setup
# =============================================================================
# The first cell of the L7b lab runs this file. The file has three sections,
# in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder, its data folder, and the week 7 data folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block, then seed the
#              random number generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L7B_ROOT)
    const L7B_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the trained model, trained_rbm_model.jld2
end
if !isdefined(@__MODULE__, :WEEK07_DATA)
    const WEEK07_DATA = joinpath(@__DIR__, "..", "data") # the USPS digit file, usps-digits.jld2
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L7bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the USPS dataset, build, learn, sample, and MyRestrictedBoltzmannMachineModel
#
# Standard library:
using LinearAlgebra     # diagind, to zero the diagonal of the random weights
using Random            # seed!, for the random weights and the random corruption
using Statistics        # mean, for the averages
#
# Packages:
using DataFrames        # the table of reconstruction errors
using Distributions     # Categorical, the approximate data distribution
using Images            # Gray, to show a state vector as a black-and-white image
using JLD2              # load and jldsave, for the trained model file
using NNlib             # softmax, for the approximate data distribution
#
# This lab's own source, included in section 2:
using .L7bCheckIn       # checkin_number(session_code), from src/CheckIn.jl

# Seed the random number generator, so that every laptop draws the same weights and corruption:
Random.seed!(1234);
