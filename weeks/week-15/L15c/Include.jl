# =============================================================================
# CHEME 5820 | L15c local setup
# =============================================================================
# The first code cell of the L15c example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the
#              functions in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L15C_ROOT)
    const L15C_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the log entries and the vectors of the two readers
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: random_order, for the split
#
# Standard library:
using Random            # Xoshiro, for the seeded split
using Statistics        # mean and std
using Test              # @testset and @test, for the checks
#
# Packages:
using CSV               # read, for the log entries
using DataFrames        # the table of log entries and the tables of results
using Flux              # Dense, Adam, and the training functions
using Flux: logsoftmax, onehotbatch, softmax, zeros32 # the functions of the decision heads
using JLD2              # load, for the vectors of the two readers
using Plots             # the bar charts
using PrettyTables      # pretty_table
#
# This meeting's own source:

# This file defines a type, so the guard skips the file on a rerun -
if !isdefined(@__MODULE__, :MyDecisionHeads)
    include(joinpath(@__DIR__, "src", "Decision.jl")) # the split, the heads, and the scores
end
