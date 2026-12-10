# =============================================================================
# CHEME 5820 | L7c local setup
# =============================================================================
# The first code cell of the L7c example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and the week 7 data folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the
#              stochastic attention functions in src/Compute.jl
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L7C_ROOT)
    const L7C_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :WEEK07_DATA)
    const WEEK07_DATA = joinpath(@__DIR__, "..", "data") # the MNIST digit file, mnist-digits-1000.jld2
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the MNIST digit dataset
#
# Standard library:
using LinearAlgebra     # norm, to normalize the stored images
using Random            # seed!, for the optional seed of the stochastic runs
using Statistics        # mean, to center the stored images
#
# Packages:
using Images            # Gray and mosaicview, to show the digit images
using NNlib             # softmax, for the attention weights
using Plots             # the plot of the signal-to-noise ratio

# The example's stochastic attention functions. The file needs the packages above and defines
# functions only, so including it again is harmless.
include(joinpath(@__DIR__, "src", "Compute.jl"))
