# =============================================================================
# CHEME 5820 | L4b local setup
# =============================================================================
# The first cell of the L4b lab notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and the week 4 data folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L4B_ROOT)
    const L4B_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :WEEK04_DATA)
    const WEEK04_DATA = joinpath(@__DIR__, "..", "data") # the market file, shared by the L4a example and the L4b lab
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L4bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: log_growth_matrix
#
# Standard library:
using LinearAlgebra     # I, Symmetric, and norm, for the kernel systems and the relative errors
using Random            # seed! and randperm, for the random split of the trading days
using Statistics        # cor, mean, and std, for the correlation and the z-score scaling
#
# Packages:
using DataFrames        # the price tables and the tables of errors
using JLD2              # load, to read the market file
using KernelFunctions   # SqExponentialKernel and with_lengthscale, the kernel function
using Plots             # the plot of the growth rate and its moving averages
using PrettyTables      # pretty_table for the tables of errors
#
# This lab's own source, included in section 2:
using .L4bCheckIn       # checkin_number(session_code), from src/CheckIn.jl
