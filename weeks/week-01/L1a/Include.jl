# =============================================================================
# CHEME 5820 | L1a local setup
# =============================================================================
# The first code cell of the L1a demo runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder, its data folder, and its output folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the demo
#              functions and the small transformer in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L1A_ROOT)
    const L1A_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(L1A_ROOT, "data") # the digit images and the trained transformer
end
if !isdefined(@__MODULE__, :_PATH_TO_TMP)
    const _PATH_TO_TMP = joinpath(L1A_ROOT, "tmp") # the movie that the demo writes
end
mkpath(_PATH_TO_TMP); # a fresh download has no output folder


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
using Downloads         # download, for the corpus download in src/Shakespeare.jl, which the demo never calls
using LinearAlgebra     # norm, to give every image length one
using Random            # seed!, for the random choices of the demo
using Statistics        # mean, to center the images
using Test              # @test, for the check of the transformer
#
# Packages:
using Flux              # the layers of the transformer, and loadmodel!
using Images            # Gray, to show the images
using JLD2              # load, to read the trained transformer
using NNlib             # softmax
using Plots             # the movie and the bar chart
using StatsBase         # sample and Weights, to pick the next character

# The small transformer defines types. Each type is defined once, so the guard skips the files on a rerun -
if !isdefined(@__MODULE__, :NanoGPT)
    include(joinpath(@__DIR__, "src", "Shakespeare.jl"))
    include(joinpath(@__DIR__, "src", "CausalAttention.jl"))
    include(joinpath(@__DIR__, "src", "DecoderBlock.jl"))
    include(joinpath(@__DIR__, "src", "NanoGPT.jl"))
end

# These files define functions only, so including them again is harmless -
include(joinpath(@__DIR__, "src", "Sample.jl"))
include(joinpath(@__DIR__, "src", "Demo.jl"))
include(joinpath(@__DIR__, "src", "Writer.jl"))
