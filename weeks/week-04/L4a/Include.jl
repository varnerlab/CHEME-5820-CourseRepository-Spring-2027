# =============================================================================
# CHEME 5820 | L4a local setup
# =============================================================================
# The first cell of the L4a example notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder, its data folder, and the week 4 data folder
#   2. CODE    load the root bootstrap
#   3. IMPORTS every `using` for this meeting, in one block
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L4A_ROOT)
    const L4A_ROOT = @__DIR__
    const _PATH_TO_DATA = joinpath(L4A_ROOT, "data") # Ticker-data.csv, the name and sector of each firm
end
if !isdefined(@__MODULE__, :WEEK04_DATA)
    const WEEK04_DATA = joinpath(@__DIR__, "..", "data") # the market file, shared by the L4a example and the L4b lab
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package: log_growth_matrix
#
# Standard library:
using LinearAlgebra     # I and eigen, for the centering matrix and the eigendecompositions
using Statistics        # mean, to check that the centered columns have zero mean
#
# Packages:
using CSV               # CSV.read, to read Ticker-data.csv
using DataFrames        # the price tables and the tables of ranked firms
using JLD2              # load, to read the market file
using KernelFunctions   # SqExponentialKernel, for the feature Gram matrix
using PrettyTables      # pretty_table for the tables of ranked firms
