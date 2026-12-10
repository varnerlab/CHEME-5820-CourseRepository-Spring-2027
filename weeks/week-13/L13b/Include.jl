# =============================================================================
# CHEME 5820 | L13b local setup
# =============================================================================
# The first code cell of the L13b lab runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data folder
#   2. CODE    load the root bootstrap and this lab's check-in source
#   3. IMPORTS every `using` for this meeting, in one block, then the NanoGPT
#              model in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L13B_ROOT)
    const L13B_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the Shakespeare corpus, input.txt, and the trained NanoGPT
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This lab's own source:
if !isdefined(@__MODULE__, :L13bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using Downloads         # download, for the corpus download in src/Shakespeare.jl, which never runs because data/input.txt is committed
using Random            # seed! and MersenneTwister, for the batches and the samples
using Statistics        # mean and quantile, for the losses and the heatmap colors
#
# Packages:
using Flux              # Dense, Chain, LayerNorm, Adam, withgradient, and loadmodel!, for the NanoGPT model
using JLD2              # load and jldsave, for the trained NanoGPT
using NNlib             # softmax and batched_mul, for the causal attention layer
using Plots             # the loss curves and the attention heatmap
using StatsBase         # sample and Weights, to draw the next character
#
# This lab's own source, included in section 2:
using .L13bCheckIn      # checkin_number(session_code), from src/CheckIn.jl

# The lab seeds the random number generator here, as the 2026 lab did -
Random.seed!(42);

# The NanoGPT model defines types. Each type is defined once, so the guard skips the files on a rerun;
# the sampling file defines functions only, so including it again is harmless -
if !isdefined(@__MODULE__, :NanoGPT)
    include(joinpath(@__DIR__, "src", "Shakespeare.jl"))
    include(joinpath(@__DIR__, "src", "CausalAttention.jl"))
    include(joinpath(@__DIR__, "src", "DecoderBlock.jl"))
    include(joinpath(@__DIR__, "src", "NanoGPT.jl"))
end
include(joinpath(@__DIR__, "src", "Sample.jl"))
