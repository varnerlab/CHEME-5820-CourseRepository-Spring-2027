# =============================================================================
# CHEME 5820 | L8a local setup
# =============================================================================
# The first code cell of the L8a example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and the week 8 data folder
#   2. CODE    load the root bootstrap and the network type in src/Types.jl
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L8A_ROOT)
    const L8A_ROOT = @__DIR__ # holds the trained network, model-state-T3000-P500-E250-N512.jld2
end
if !isdefined(@__MODULE__, :WEEK08_DATA)
    const WEEK08_DATA = joinpath(@__DIR__, "..", "data") # the MNIST digits file, mnist-digits-3000.jld2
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
using Statistics        # mean, to average the loss
#
# Packages:
using Flux              # Chain, Dense, Momentum, and train!, to build and train the network
using Images            # Gray, to show a digit image
using JLD2              # load and jldsave, for the trained network file
using NNlib             # relu and softmax, the activation functions
using OneHotArrays      # onehot and OneHotVector, for the digit labels
using ProgressMeter     # @showprogress, for the optional training loop

# The network type. The file needs Flux and defines one type only, so including it again is harmless.
include(joinpath(@__DIR__, "src", "Types.jl"))
