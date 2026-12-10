# =============================================================================
# CHEME 5820 | L8c local setup
# =============================================================================
# The first code cell of the L8c example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the
#              diffusion functions in src/Diffusion.jl
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L8C_ROOT)
    const L8C_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Standard library:
using LinearAlgebra     # norm, the distance from a sample to a mixture mean
using Random            # seed!, for the optional seed of the random draws
using Statistics        # mean and std, for the losses and the samples
using Test              # @test and @testset for the checks
#
# Packages:
using DataFrames        # the tables of losses and of samples
using Flux              # Chain, Dense, Adam, and withgradient, for the score network
using Plots             # the training points, the loss, the score fields, and the samples

# The diffusion functions. The file needs the packages above and defines functions only, so
# including it again is harmless.
include(joinpath(@__DIR__, "src", "Diffusion.jl"))
