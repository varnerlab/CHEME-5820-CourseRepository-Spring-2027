# =============================================================================
# CHEME 5820 | L9a local setup
# =============================================================================
# The first code cell of each L9a example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the bag of
#              words, TF-IDF, PMI, and CBOW functions in src/
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L9A_ROOT)
    const L9A_ROOT = @__DIR__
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
using LinearAlgebra     # dot and norm, for the cosine similarity
#
# Packages:
using DataFrames        # the table of word pairs and their cosine similarities
using Plots             # the plot of the training loss
using PrettyTables      # pretty_table, to print the table of word pairs

# The bag of words, TF-IDF, PMI, and CBOW functions. Each file defines functions only, so including
# it again is harmless.
include(joinpath(@__DIR__, "src", "BagOfWords.jl"))
include(joinpath(@__DIR__, "src", "TFIDF.jl"))
include(joinpath(@__DIR__, "src", "PMI.jl"))
include(joinpath(@__DIR__, "src", "CBOW.jl"))
