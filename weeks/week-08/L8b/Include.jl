# =============================================================================
# CHEME 5820 | L8b local setup
# =============================================================================
# The first cell of the L8b lab runs this file. The file has three sections,
# in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data folder
#   2. CODE    load the root bootstrap, this lab's check-in source, the
#              network type in src/Types.jl, and the codes in src/Compute.jl
#   3. IMPORTS every `using` for this meeting, in one block, then seed the
#              random number generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L8B_ROOT)
    const L8B_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the credit file and the two trained networks
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L8bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using Random            # seed!, for the split into training and test records
using Statistics        # mean and std, to standardize the features
#
# Packages:
using CSV               # read, to load the credit file
using DataFrames        # the credit records, the confusion matrices, and the table of widths
using Flux              # Chain, Dense, Momentum, and train!, to build and train the network
using JLD2              # load and jldsave, for the trained network files
using NNlib             # tanh_fast and softmax, the activation functions
using OneHotArrays      # onehot and OneHotVector, for the class labels
#
# This lab's own source, included in section 2:
using .L8bCheckIn       # checkin_number(session_code), from src/CheckIn.jl

# The network type and the codes of the categorical fields. Each file defines a type or functions
# only, so including it again is harmless.
include(joinpath(@__DIR__, "src", "Types.jl"))
include(joinpath(@__DIR__, "src", "Compute.jl"))

# Seed the random number generator, so that every laptop draws the same training and test records:
Random.seed!(1234);
