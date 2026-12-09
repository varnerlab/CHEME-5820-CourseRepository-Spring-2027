# =============================================================================
# CHEME 5820 | L3b local setup
# =============================================================================
# The first cell of the L3b lab notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and the week 3 data folder
#   2. CODE    load the root bootstrap and this lab's source files
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L3B_ROOT)
    const L3B_ROOT = @__DIR__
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

# Your code, src/Compute.jl. This include has no guard of its own, so that rerunning the setup
# cell reloads your saved changes. The notebook calls each function with the module name in front,
# for example L3bSoftmax.softmax(...), so that every call uses the reloaded module.
# The validation suite loads src/Compute-solution.jl first, which defines L3B_REFERENCE_SOLUTION,
# and then this include is skipped.
if !isdefined(@__MODULE__, :L3B_REFERENCE_SOLUTION)
    include(joinpath(@__DIR__, "src", "Compute.jl"))
end

# The check-in number:
if !isdefined(@__MODULE__, :L3bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: build, learn, and classify for logistic regression
#
# Standard library:
using LinearAlgebra     # dot, for the logistic loss
using Random            # Xoshiro, for the random parameters of the gradient check
using Statistics        # mean and std, to standardize the features
using Test              # @testset and @test for the check cells
#
# Packages:
using DataFrames        # the comparison and confusion tables
using JLD2              # load, to read the digits file
using Plots             # the digit images and the histogram of the score sums
using PrettyTables      # pretty_table for the comparison and confusion tables
#
# This lab's own source, included in section 2:
using .L3bCheckIn       # checkin_number(session_code), from src/CheckIn.jl
