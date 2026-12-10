# =============================================================================
# CHEME 5820 | L12b local setup
# =============================================================================
# The first code cell of the L12b lab runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block, then the Elman RNN
#              type and the simulation functions in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L12B_ROOT)
    const L12B_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L12bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package, including its HockinMannModel module
#
# The coagulation model type. The lab's simulation functions call each function of the model as
# HockinMannModel.simulate(...), so that it does not clash with the course package's simulate(...):
using VLDataScienceMachineLearningPackage.HockinMannModel: HockinMann2002
#
# Standard library:
using Random            # seed!, randperm, and MersenneTwister, for the split and the initial weights
using Statistics        # mean, for the prediction errors
#
# Packages:
using DataFrames        # the table of thrombin generation features
using Flux              # withgradient, Adam, ClipGrad, OptimiserChain, and loadmodel!, for the Elman RNN
using JLD2              # load and jldsave, for the saved Elman RNN
using NNlib             # sigmoid, for the output of the Elman RNN
using Plots             # the thrombin curves and the loss curve
using PrettyTables      # pretty_table, to print the tables
#
# This lab's own source, included in section 2:
using .L12bCheckIn      # checkin_number(session_code), from src/CheckIn.jl

# The Elman RNN type and its functions, and the simulation and normalization functions. The type is
# defined once, so the guard skips the Elman RNN file on a rerun; the simulation file defines
# functions only, so including it again is harmless.
if !isdefined(@__MODULE__, :MyElmanRNNModel)
    include(joinpath(@__DIR__, "src", "ElmanRNN.jl"))
end
include(joinpath(@__DIR__, "src", "Simulation.jl"))
