# CHEME 5820 | L14b local setup

# Locate the lab files from either the checkout or the extracted bundle -
if !isdefined(@__MODULE__, :L14B_ROOT)
    const L14B_ROOT = @__DIR__
end

# Activate the shared environment once per kernel -
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) || Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# Reload saved edits unless the reference functions are already in use -
if !isdefined(@__MODULE__, :L14B_REFERENCE_SOLUTION)

    # Only the solution notebook requests the completed file -
    reference = isdefined(@__MODULE__, :L14B_USE_SOLUTION) && L14B_USE_SOLUTION
    include(joinpath(@__DIR__, "src", reference ? "Compute-solution.jl" : "Compute.jl"))
end

# Load the check-in separately from the functions under development -
if !isdefined(@__MODULE__, :L14bCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end

# Import the tools used by the notebook cells -
using Test, Statistics, Random, DataFrames
using .L14bCheckIn
using LinearAlgebra

# Share the simulator and the window boundaries with the predictive model -
if !isdefined(@__MODULE__, :ReactorWindows)
    include(joinpath(COURSE_ROOT, "code", "src", "ReactorWindows.jl"))
end
include(joinpath(@__DIR__, "src", "Encoder.jl"))
