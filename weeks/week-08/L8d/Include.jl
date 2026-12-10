# =============================================================================
# CHEME 5820 | L8d local setup
# =============================================================================
# The first cell of the L8d lab notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and the week 8 data folder
#   2. CODE    load the root bootstrap and this lab's source files
#   3. IMPORTS every `using` for this meeting, in one block, then the
#              stochastic attention functions in src/StochasticAttention.jl,
#              then seed the random number generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L8D_ROOT)
    const L8D_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :WEEK08_DATA)
    const WEEK08_DATA = joinpath(@__DIR__, "..", "data") # the digits file, shared by the week 8 meetings
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# Your code, src/Compute.jl. This include has no guard of its own, so that rerunning the setup
# cell reloads your saved changes. The notebook calls each function with the module name in front,
# for example L8dDiffusion.dsm_loss(...), so that every call uses the reloaded module.
# The validation suite loads src/Compute-solution.jl first, which defines L8D_REFERENCE_SOLUTION,
# and then this include is skipped.
if !isdefined(@__MODULE__, :L8D_REFERENCE_SOLUTION)
    include(joinpath(@__DIR__, "src", "Compute.jl"))
end

# The check-in number:
if !isdefined(@__MODULE__, :L8dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the MNIST digit dataset
#
# Standard library:
using LinearAlgebra     # norm, to scale the stored images for stochastic attention
using Random            # seed!, for the noise and the random starts of both samplers
using Statistics        # mean, for the loss plot and the pairwise similarity
using Test              # @testset and @test for the check cells
#
# Packages:
using DataFrames        # the table that compares the two samplers
using Flux              # gradient, for the check of the loss
using Images            # Gray and mosaicview, to show the digit images
using NNlib             # softmax, for the attention weights
using Plots             # the plot of the training loss
#
# This lab's own source, included in section 2:
using .L8dCheckIn       # checkin_number(session_code), from src/CheckIn.jl

# The stochastic attention functions of the L7d lab. The file needs the packages above and defines
# functions only, so including it again is harmless.
include(joinpath(@__DIR__, "src", "StochasticAttention.jl"))

# Seed the random number generator, so that every laptop trains the same network and draws the same samples:
Random.seed!(1234);
