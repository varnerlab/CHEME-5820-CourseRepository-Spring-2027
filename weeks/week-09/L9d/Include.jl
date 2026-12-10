# =============================================================================
# CHEME 5820 | L9d local setup
# =============================================================================
# The first code cell of the L9d lab runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block, then the CBOW,
#              skip-gram, and negative sampling functions in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L9D_ROOT)
    const L9D_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the corpus, chemistry-corpus.txt, and the three trained models
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L9dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using LinearAlgebra     # dot and norm, for the cosine similarity
using Random            # seed!, for the training branches
#
# Packages:
using DataFrames        # the table of nearest neighbors
using JLD2              # jldopen and jldsave, for the trained model files
using NNlib             # sigmoid, for the negative sampling loss
using Plots             # the loss curves
using StatsBase         # sample and Weights, to draw the negative samples
#
# This lab's own source, included in section 2:
using .L9dCheckIn       # checkin_number(session_code), from src/CheckIn.jl

# The CBOW, skip-gram, and negative sampling functions. Each file defines functions only, so
# including it again is harmless.
include(joinpath(@__DIR__, "src", "CBOW.jl"))
include(joinpath(@__DIR__, "src", "SkipGram.jl"))
include(joinpath(@__DIR__, "src", "NegativeSampling.jl"))
