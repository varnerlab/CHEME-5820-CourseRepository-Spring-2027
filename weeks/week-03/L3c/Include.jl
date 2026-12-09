# =============================================================================
# CHEME 5820 | L3c local setup
# =============================================================================
# The first cell of the L3c example notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and the week 3 data folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L3C_ROOT)
    const L3C_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :WEEK03_DATA)
    const WEEK03_DATA = joinpath(@__DIR__, "..", "data") # the digits file, shared by the week 3 meetings
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: build, learn, logits, and classify for softmax regression
#
# Standard library:
using Test              # @test and @testset for the checks
#
# Packages:
using JLD2              # load, to read the digits file
using DataFrames        # the table of confidence bins
using Plots             # the reliability diagrams and the log loss against the temperature
using PrettyTables      # pretty_table for the table of confidence bins
