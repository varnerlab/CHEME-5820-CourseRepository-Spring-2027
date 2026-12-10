# =============================================================================
# CHEME 5820 | L6b local setup
# =============================================================================
# The first cell of the L6b lab and of the L6b synthetic market data example
# runs this file. The file has three sections, in the same form as
# weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and the week 6 data folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block, then seed the
#              random number generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L6B_ROOT)
    const L6B_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :WEEK06_DATA)
    const WEEK06_DATA = joinpath(@__DIR__, "..", "data") # the market file, sp500-daily-vwap-2014-2024.jld2
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L6bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: log_growth_matrix, build, and recover
#
# Standard library:
using LinearAlgebra     # norm, to scale each memory and each random query
using Random            # randn, for the random queries and the noise
using Statistics        # mean and std, for the scaling and the spread of the growth rates
#
# Packages:
using DataFrames        # one DataFrame of prices per ticker, and the tables of results
using JLD2              # load, to read the market file
using Plots             # the plots of the entropy sweep and the example's diagnostics
using PrettyTables      # pretty_table for the tables of results
using StatsBase         # autocor, for the example's autocorrelation diagnostics
using StatsPlots        # density, for the example's growth rate distributions
#
# This lab's own source, included in section 2:
using .L6bCheckIn       # checkin_number(session_code), from src/CheckIn.jl

# Seed the random number generator, so that every laptop draws the same queries:
Random.seed!(1234);
