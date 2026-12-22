# CHEME 5820 | L15d local setup

# Locate the lab files from either the checkout or the extracted bundle -
if !isdefined(@__MODULE__, :L15D_ROOT)
    const L15D_ROOT = @__DIR__
end

# Activate the shared environment once per kernel -
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) || Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# Reload saved edits unless the reference functions are already in use -
if !isdefined(@__MODULE__, :L15D_REFERENCE_SOLUTION)

    # Only the solution notebook requests the completed file -
    reference = isdefined(@__MODULE__, :L15D_USE_SOLUTION) && L15D_USE_SOLUTION
    include(joinpath(@__DIR__, "src", reference ? "Compute-solution.jl" : "Compute.jl"))
end

# Load the check-in separately from the functions under development -
if !isdefined(@__MODULE__, :L15dCheckIn)
    include(joinpath(@__DIR__, "src", "CheckIn.jl"))
end

# Import the tools used by the notebook cells -
using Test, Statistics, Random, DataFrames
using .L15dCheckIn
using Flux
using Flux: logsoftmax, onehotbatch, softmax, zeros32

# Load the same window, checkpoint and decision functions used in the examples -
if !isdefined(@__MODULE__, :ReactorJEPA)
    include(joinpath(COURSE_ROOT, "code", "src", "ReactorWindows.jl"))
    include(joinpath(COURSE_ROOT, "code", "src", "ReactorJEPA.jl"))
end

# The decision heads depend on a type that can be defined only once -
if !isdefined(@__MODULE__, :MyDecisionHeads)
    include(joinpath(@__DIR__, "..", "L15c", "src", "Decision.jl"))
end
include(joinpath(@__DIR__, "src", "Batches.jl"))
