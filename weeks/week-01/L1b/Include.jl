# =============================================================================
# CHEME 5820 | L1b local setup
# =============================================================================
# The first cell of the L1b notebook runs this file. The file has three
# sections, in the same form as weeks/week-00/W0a/Include.jl:
#
#   1. PATHS   locate this folder, so nothing depends on the working directory
#   2. CODE    load the root bootstrap and this meeting's source files
#   3. IMPORTS every `using` for this meeting, in one block
#
# The root Include.jl activates the one pinned course environment at the top
# of the repository, so this folder has no Project.toml of its own.
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# The guard makes rerunning the setup cell harmless: a `const` cannot be set twice.
if !isdefined(@__MODULE__, :L1B_ROOT)
    const L1B_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# Load the root bootstrap, unless a completed bootstrap is already active.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# This meeting's own source, one module per file:
if !isdefined(@__MODULE__, :L1bGreetings)
    include(joinpath(@__DIR__, "src", "Greetings.jl"))
end
if !isdefined(@__MODULE__, :L1bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Already imported by the root bootstrap:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using Random            # Xoshiro, a seeded random number generator, so every laptop draws the same points
using Statistics        # mean
using Test              # @test and @testset for the system check
#
# Packages:
using Distributions     # MvNormal, the bivariate normal distribution of Task 3
using Plots             # scatter, vline!, and hline! for the plot of the data cloud
#
# This meeting's own source, included in section 2:
using .L1bGreetings     # greetings(netid), from src/Greetings.jl
using .L1bCheckIn       # checkin_number(session_code), from src/CheckIn.jl
