# =============================================================================
# CHEME 5820 | L5d local setup
# =============================================================================
# The first cell of each L5d lab notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and the week 5 data folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block, then seed the
#              random number generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L5D_ROOT)
    const L5D_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :WEEK05_DATA)
    const WEEK05_DATA = joinpath(@__DIR__, "..", "data") # the USPS digit file, usps-digits.jld2
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L5dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the USPS and uncorrelated image datasets, build, and recover
#
# Standard library:
using LinearAlgebra     # pinv, Diagonal, and diag, for the pseudo-inverse weights
using Random            # shuffle!, for the random training and test images
using Statistics        # cor and mean, for the correlation matrices and the accuracy
#
# Packages:
using DataFrames        # the table of predicted labels
using Distances         # hamming, the number of pixels that differ between two images
using Images            # Gray, to show a state vector as a black-and-white image
using PrettyTables      # pretty_table for the table of predicted labels
#
# This lab's own source, included in section 2:
using .L5dCheckIn       # checkin_number(session_code), from src/CheckIn.jl

# Seed the random number generator, so that every laptop picks the same training and test images:
Random.seed!(1234);
