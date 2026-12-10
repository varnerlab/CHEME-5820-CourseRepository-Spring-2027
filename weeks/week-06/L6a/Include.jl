# =============================================================================
# CHEME 5820 | L6a local setup
# =============================================================================
# The first cell of the L6a example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its face images
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then seed the
#              random number generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L6A_ROOT)
    const L6A_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_IMAGES)
    const _PATH_TO_IMAGES = joinpath(L6A_ROOT, "images") # the 250 grayscale face images, 200 × 200 pixels each
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: build, recover, and MyModernHopfieldNetworkModel
#
# Standard library:
using LinearAlgebra     # norm, to scale each image vector to unit length
using Random            # rand, for the random set of images to store
using Statistics        # mean, to center each image vector
#
# Packages:
using FileIO            # FileIO.load, to read each image file
using Images            # Gray and N0f8, for the grayscale images
using NNlib             # softmax, for the probability vector over the stored images

# Seed the random number generator, so that every laptop stores the same images:
Random.seed!(1234);
