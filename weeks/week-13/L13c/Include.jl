# =============================================================================
# CHEME 5820 | L13c local setup
# =============================================================================
# The first code cell of each L13c notebook with code runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its data folder
#   2. CODE    load the root bootstrap and the two language models in src/
#   3. IMPORTS every `using` for this meeting, in one block, then the corpus
#              functions in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L13C_ROOT)
    const L13C_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_DATA)
    const _PATH_TO_DATA = joinpath(@__DIR__, "data") # the Shakespeare corpus, input.txt, and the two trained models
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# The two language models. Each file defines types, so the guards skip the files on a rerun:
if !isdefined(@__MODULE__, :L13cS4LanguageModel)
    include(joinpath(@__DIR__, "src", "S4LanguageModel.jl"))
end
if !isdefined(@__MODULE__, :L13cNanoGPT)
    include(joinpath(@__DIR__, "src", "NanoGPTModel.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: the diagonal state space layer
#
# Standard library:
using Downloads         # download, for the corpus download in src/Shakespeare.jl, which never runs because data/input.txt is committed
using Random            # Xoshiro, for the seeded samples
using Statistics        # mean, median, and quantile, for the memory lengths
using Test              # @testset and @test, for the checks
#
# Packages:
using DataFrames        # the tables of losses and memory lengths
using Flux              # loadmodel!, to load the trained weights
using JLD2              # load, for the two trained models
using Plots             # the convolution kernels and the fit of the advanced notebook
using PrettyTables      # pretty_table
#
# This meeting's own source, included in section 2:
using .L13cS4LanguageModel # S4LanguageModel, generate, generate_with_recurrence, and the loss functions
using .L13cNanoGPT      # NanoGPT and nanogpt_loss

# The corpus functions define one type, so the guard skips the file on a rerun -
if !isdefined(@__MODULE__, :CharVocabulary)
    include(joinpath(@__DIR__, "src", "Shakespeare.jl"))
end

# The kernel functions of the advanced notebook. This file defines functions only, so including it again is harmless -
include(joinpath(@__DIR__, "src", "KernelGradient.jl"))
