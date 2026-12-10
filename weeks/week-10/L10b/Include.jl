# =============================================================================
# CHEME 5820 | L10b local setup
# =============================================================================
# The first cell of the L10b lab notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder and its digit images
#   2. CODE    load the root bootstrap and the check-in number
#   3. IMPORTS every `using` for this meeting, in one block, then the spiking
#              memory type and functions in src/, then seed the random number
#              generator
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guards make rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L10B_ROOT)
    const L10B_ROOT = @__DIR__
end
if !isdefined(@__MODULE__, :_PATH_TO_MNIST)
    const _PATH_TO_MNIST = joinpath(@__DIR__, "data", "mnist") # 30 images of each digit, one folder per digit
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# The check-in number:
if !isdefined(@__MODULE__, :L10bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package, including build(...)
#
# Standard library:
using Random            # seed!, for the Poisson spike trains and the random keys
using Statistics        # mean, std, and cor, for the firing rates and the recall correlation
#
# Packages:
using DataFrames        # the recall tables
using FileIO            # load, to read the digit images
using Images            # Gray, to turn each digit image into gray levels
using Plots             # the rasters, traces, and digit images
using PrettyTables      # pretty_table, to print the recall tables
#
# This lab's own source, included in section 2:
using .L10bCheckIn      # checkin_number(session_code), from src/CheckIn.jl

# The spiking memory type, its build(...) method, the LIF, trace, write, and recall functions, and
# the digit image files. The type is defined once, so the guard skips the files on a rerun.
if !isdefined(@__MODULE__, :MySpikingHMemNetwork)
    include(joinpath(@__DIR__, "src", "Types.jl"))
    include(joinpath(@__DIR__, "src", "Factory.jl"))
    include(joinpath(@__DIR__, "src", "Compute.jl"))
    include(joinpath(@__DIR__, "src", "Files.jl"))
end

# Seed the random number generator. The lab's cells also seed their own draws:
Random.seed!(1234);
