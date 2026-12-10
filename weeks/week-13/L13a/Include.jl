# =============================================================================
# CHEME 5820 | L13a local setup
# =============================================================================
# The first code cell of each L13a notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the
#              self-attention classifier and the NanoGPT model in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L13A_ROOT)
    const L13A_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the GloVe vectors, the Shakespeare corpus, and the trained NanoGPT
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using Downloads         # download, for the corpus download in src/Shakespeare.jl, which never runs because data/input.txt is committed
using LinearAlgebra     # dot, for the variance of the dot product
using Random            # seed!, randperm, shuffle, and MersenneTwister, for the splits, the reviews, and the samples
using Statistics        # mean, var, and quantile
#
# Packages:
using DataFrames        # the reviews and the result tables
using Flux              # Dense, Chain, LayerNorm, Adam, withgradient, and loadmodel!, for both models
using JLD2              # load and jldsave, for the trained models
using NNlib             # softmax and batched_mul, for the attention layers
using Plots             # the loss curves and the attention heatmaps
using PrettyTables      # pretty_table, to print the tables
using StatsBase         # sample and Weights, to draw the next character

# The NanoGPT example seeds the random number generator here, as the 2026 example did -
Random.seed!(42);

# The review generator, the GloVe reader, and the embedding functions define functions only, so
# including them again is harmless -
include(joinpath(@__DIR__, "src", "Reviews.jl"))
include(joinpath(@__DIR__, "src", "GloVeUtils.jl"))
include(joinpath(@__DIR__, "src", "Embeddings.jl"))

# The self-attention classifier and the NanoGPT model define types. Each type is defined once, so the
# guards skip the files on a rerun -
if !isdefined(@__MODULE__, :AttentionClassifier)
    include(joinpath(@__DIR__, "src", "Attention.jl"))
end
if !isdefined(@__MODULE__, :NanoGPT)
    include(joinpath(@__DIR__, "src", "Shakespeare.jl"))
    include(joinpath(@__DIR__, "src", "CausalAttention.jl"))
    include(joinpath(@__DIR__, "src", "DecoderBlock.jl"))
    include(joinpath(@__DIR__, "src", "NanoGPT.jl"))
end
include(joinpath(@__DIR__, "src", "Sample.jl"))
