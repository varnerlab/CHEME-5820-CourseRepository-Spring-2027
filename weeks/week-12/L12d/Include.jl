# =============================================================================
# CHEME 5820 | L12d local setup
# =============================================================================
# The first code cell of the L12d lab runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block, then the bioreactor
#              model and the LSTM in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L12D_ROOT)
    const L12D_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L12dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using Random            # seed!, rand, randperm, and MersenneTwister, for the feed policies, the split, and the initial weights
using Statistics        # mean, for the prediction errors
#
# Packages:
using DataFrames        # the tables of bioreactor results
using Flux              # withgradient, Adam, ClipGrad, OptimiserChain, and loadmodel!, for the LSTM
using JLD2              # load and jldsave, for the saved LSTM
using NNlib             # sigmoid, for the gates and the output of the LSTM
using OrdinaryDiffEq    # ODEProblem, solve, Tsit5, and the feed callbacks, for the bioreactor model
using OrdinaryDiffEq: solve # the course package also exports a solve(...), so this line picks the ODE solver's
using Plots             # the bioreactor trajectories and the loss curve
using PrettyTables      # pretty_table, to print the tables
#
# This lab's own source, included in section 2:
using .L12dCheckIn      # checkin_number(session_code), from src/CheckIn.jl

# The bioreactor parameter type and the LSTM type, and their functions. Each type is defined once, so
# the guard skips the files on a rerun.
if !isdefined(@__MODULE__, :MyLSTMModel)
    include(joinpath(@__DIR__, "src", "Types.jl"))
    include(joinpath(@__DIR__, "src", "Parameters.jl"))
    include(joinpath(@__DIR__, "src", "Kinetics.jl"))
    include(joinpath(@__DIR__, "src", "MassBalances.jl"))
    include(joinpath(@__DIR__, "src", "Simulation.jl"))
    include(joinpath(@__DIR__, "src", "LSTM.jl"))
end
