# =============================================================================
# CHEME 5820 | L7a local setup
# =============================================================================
# The first code cell of the L7a example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the training
#              function in src/Compute.jl
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L7A_ROOT)
    const L7A_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: build, sample, and MySimpleBoltzmannMachineModel
#
# Standard library:
using LinearAlgebra     # diag, diagm, dot, and norm, for the weights and the energy
using Statistics        # mean, for the averages in the training function
#
# Packages:
using Plots             # the plot of the training history
using PrettyTables      # pretty_table for the tables of probabilities
using StatsBase         # Weights and sample, to draw the training patterns

# The example's training function, learn(...). The file needs the packages above and defines
# functions only, so including it again is harmless.
include(joinpath(@__DIR__, "src", "Compute.jl"))
