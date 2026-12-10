# =============================================================================
# CHEME 5820 | L10a local setup
# =============================================================================
# The first code cell of the L10a example runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block, then the Hebbian
#              memory type and functions in src/, then seed the random number
#              generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L10A_ROOT)
    const L10A_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package, including build(...)
#
# Standard library:
using LinearAlgebra     # dot and norm, for the recall correlation
using Random            # seed!, for the random key-value pairs
using Statistics        # mean, std, cor, and median, for the recall statistics
#
# Packages:
using DataFrames        # the tables of the capacity and noise sweeps
using Plots             # the heatmaps and the sweep plots
using PrettyTables      # pretty_table, to print the sweep tables

# The Hebbian memory type, its build(...) method, and its write and read functions. Each file
# defines a type or functions only; the type is defined once, so the guard skips the files on a rerun.
if !isdefined(@__MODULE__, :MyHMemMemory)
    include(joinpath(@__DIR__, "src", "Types.jl"))
    include(joinpath(@__DIR__, "src", "Factory.jl"))
    include(joinpath(@__DIR__, "src", "Compute.jl"))
end

# Seed the random number generator, so that every laptop draws the same key-value pairs:
Random.seed!(1234);
