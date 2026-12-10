# =============================================================================
# CHEME 5820 | L9b local setup
# =============================================================================
# The first code cell of the L9b lab runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block, then the CBOW
#              functions in src/CBOW.jl
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L9B_ROOT)
    const L9B_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the corpus, chemistry-corpus.txt, and the trained model, cbow_model.jld2
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L9bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using LinearAlgebra     # svd, for the projection of the embeddings onto two dimensions
using Random            # seed!, for the training branch
using Statistics        # mean, to center the embeddings
#
# Packages:
using DataFrames        # the tables of nearest neighbors and analogies
using JLD2              # jldopen and jldsave, for the trained model file
using Plots             # the loss curve and the plot of the embeddings
using PrettyTables      # pretty_table, to print the tables
#
# This lab's own source, included in section 2:
using .L9bCheckIn       # checkin_number(session_code), from src/CheckIn.jl

# The CBOW functions. The file defines functions only, so including it again is harmless.
include(joinpath(@__DIR__, "src", "CBOW.jl"))
