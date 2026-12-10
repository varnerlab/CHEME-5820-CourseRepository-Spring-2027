# =============================================================================
# CHEME 5820 | L15b local setup
# =============================================================================
# The first code cell of each L15b lab notebook runs this file. The file has
# three sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block, then the message-
#              passing layer, the MUTAG reader, and the graph drawing in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L15B_ROOT)
    const L15B_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the MUTAG molecules, mutag.jld2, and the cached sweep results
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L15bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using Random            # seed! and randperm, for the training and test split
using Statistics        # mean, for the mean-pooling readout and the average accuracies over the seeds
#
# Packages:
using DataFrames        # DataFrame, for the sweep and pooling tables
using Flux              # Dense, Dropout, Adam, relu, and gradient, for the GNN classifier
using Flux: DataLoader  # DataLoader, to mini-batch the graphs
using Flux: logitcrossentropy, onecold, onehotbatch # the loss and the one-hot labels
using GraphNeuralNetworks # GNNGraph, GNNChain, GlobalPool, mldataset2gnngraph, and the message-passing functions
using GraphNeuralNetworks: adjacency_matrix # the course package exports a function of the same name,
                        # so the lab names the graph version here
using JLD2              # load and jldsave, for the MUTAG file and the cached sweep results
using NetworkLayout     # spring, to place the atoms of a molecule drawing
using Plots             # the molecule drawing
using PrettyTables      # pretty_table, to print the pooling and sweep tables
#
# This lab's own source, included in section 2:
using .L15bCheckIn      # checkin_number(session_code), from src/CheckIn.jl

# Seed the random number generator, so that every laptop gets the same training and test split:
Random.seed!(1);

# The layer type is defined once, so the guard skips the type file and the
# Flux.@layer registration in Compute.jl on a rerun; the other files define
# functions only, so including them again is harmless -
if !isdefined(@__MODULE__, :MyCustomConvolutionLayerModel)
    include(joinpath(@__DIR__, "src", "Types.jl"))
    include(joinpath(@__DIR__, "src", "Factory.jl"))
    include(joinpath(@__DIR__, "src", "Compute.jl"))
end
include(joinpath(@__DIR__, "src", "MUTAG.jl"))
include(joinpath(@__DIR__, "src", "Drawing.jl"))
