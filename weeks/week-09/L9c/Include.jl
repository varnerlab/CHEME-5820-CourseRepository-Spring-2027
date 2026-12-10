# =============================================================================
# CHEME 5820 | L9c local setup
# =============================================================================
# The first code cell of each L9c example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the CBOW,
#              skip-gram, negative sampling, and GloVe functions in src/, then
#              seed the random number generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L9C_ROOT)
    const L9C_ROOT = @__DIR__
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
using LinearAlgebra     # dot, norm, and svd, for the cosine similarity and the projection of the embeddings
using Random            # seed!, so that every laptop trains the same embeddings
using Statistics        # mean, to center the embeddings
#
# Packages:
using DataFrames        # the tables of word pairs and their cosine similarities
using Distributions     # Categorical, to draw the negative samples
using NNlib             # softmax, for the full softmax skip-gram model
using Plots             # the loss curves and the plot of the embeddings
using PrettyTables      # pretty_table, to print the tables

# The CBOW, skip-gram, negative sampling, and GloVe functions. Each file defines functions only, so
# including it again is harmless.
include(joinpath(@__DIR__, "src", "CBOW.jl"))
include(joinpath(@__DIR__, "src", "SkipGram.jl"))
include(joinpath(@__DIR__, "src", "NegativeSampling.jl"))
include(joinpath(@__DIR__, "src", "GloVe.jl"))

# Seed the random number generator, so that every laptop trains the same embeddings:
Random.seed!(1234);
