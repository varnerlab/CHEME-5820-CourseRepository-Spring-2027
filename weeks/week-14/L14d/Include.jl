# CHEME 5820 | L14d local setup

# Locate the lab files from either the checkout or the extracted bundle -
if !isdefined(@__MODULE__, :L14D_ROOT)
    const L14D_ROOT = @__DIR__
end

# Activate the shared environment once per kernel -
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) || Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# Reload saved edits unless the reference functions are already in use -
if !isdefined(@__MODULE__, :L14D_REFERENCE_SOLUTION)

    # Only the solution notebook requests the completed file -
    reference = isdefined(@__MODULE__, :L14D_USE_SOLUTION) && L14D_USE_SOLUTION
    include(joinpath(@__DIR__, "src", reference ? "Compute-solution.jl" : "Compute.jl"))
end

# Load the check-in separately from the functions under development -
if !isdefined(@__MODULE__, :L14dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end

# Import the tools used by the notebook cells -
using Test, Statistics, Random, DataFrames
using .L14dCheckIn
using LinearAlgebra
import Flux, JLD2

# Use the same window and rollout functions in every bundle -
if !isdefined(@__MODULE__, :ReactorJEPA)
    include(joinpath(COURSE_ROOT, "code", "src", "ReactorWindows.jl"))
    include(joinpath(COURSE_ROOT, "code", "src", "ReactorJEPA.jl"))
end
include(joinpath(@__DIR__, "src", "Training.jl"))
