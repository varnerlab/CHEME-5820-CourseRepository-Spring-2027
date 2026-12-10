# =============================================================================
# CHEME 5820 | L10c local setup
# =============================================================================
# The first code cell of the L10c example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and the week 10 data folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then seed the
#              random number generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L10C_ROOT)
    const L10C_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :WEEK10_DATA)
    const WEEK10_DATA = joinpath(@__DIR__, "..", "data") # the digits file, mnist-digits-1000.jld2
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
using LinearAlgebra     # svd, for the PCA projection
using Random            # seed! and shuffle, for the mini-batches
using Statistics        # mean, to center the images for PCA
#
# Packages:
using Flux              # Chain, Dense, Adam, and the training functions
using Plots             # the loss curve, the embeddings, and the reconstructions

# Seed the random number generator, so that every laptop trains the same autoencoder:
Random.seed!(1234);
