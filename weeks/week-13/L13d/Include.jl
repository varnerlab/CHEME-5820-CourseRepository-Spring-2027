# CHEME 5820 | L13d local setup

# Locate the lab files from either the checkout or the extracted bundle -
if !isdefined(@__MODULE__, :L13D_ROOT)
    const L13D_ROOT = @__DIR__
end

# Activate the shared environment once per kernel -
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) || Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# Reload saved edits unless the reference functions are already in use -
if !isdefined(@__MODULE__, :L13D_REFERENCE_SOLUTION)
    include(joinpath(@__DIR__, "src", "Compute.jl"))
end

# Load the check-in separately from the functions under development -
if !isdefined(@__MODULE__, :L13dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end

# Import the tools used by the notebook cells -
using Test, Statistics, Random, DataFrames
using .L13dCheckIn

# Keep the batch and emulator types intact when reloading student code -
if !isdefined(@__MODULE__, :L13dRuns)
    include(joinpath(@__DIR__, "src", "Runs.jl"))
    include(joinpath(@__DIR__, "src", "Emulators.jl"))
end
using .L13dRuns, .L13dEmulators
