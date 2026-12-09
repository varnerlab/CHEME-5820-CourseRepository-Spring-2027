# =============================================================================
# CHEME 5820 | W0a local setup
# =============================================================================
# Every class-meeting folder carries one of these, and running it from the first
# cell of the notebook is the only setup a student performs.
#
# The file is in three sections, in this order:
#
#   1. PATHS   locate this folder, so nothing depends on the working directory
#   2. CODE    load the root bootstrap and any source this meeting needs
#   3. IMPORTS every `using` for this meeting, in one block
#
# Section 3 is deliberately the only place a `using` appears. To see what a
# notebook can call, read that block and nothing else.
#
# The root bootstrap in section 2 activates the single pinned course environment
# (root Project.toml and Manifest.toml). That is why no weekly folder carries a
# Project.toml of its own: a cloned repository and an extracted weekly bundle
# resolve to the same package versions the material was written against.
# =============================================================================


# --- 1. PATHS ----------------------------------------------------------------
# `@__DIR__` is the folder holding *this* file, not `pwd()`, so the joins below
# hold whether the notebook was launched from here or from the repository root.
# The guard makes re-running the setup cell harmless, which matters because a
# `const` may not be rebound once it is set.
if !isdefined(@__MODULE__, :W0A_ROOT)
    const W0A_ROOT = @__DIR__
end


# --- 2. CODE -----------------------------------------------------------------
# The repository root `Include.jl` activates the course environment and imports
# the course package. It is the only place environment handling lives.
# Reuse a completed bootstrap; reload it if the active project has changed.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED) ||
        Base.active_project() != COURSE_PROJECT
    include(joinpath(@__DIR__, "..", "..", "..", "Include.jl"))
end

# `Week00Toolchain` holds this meeting's own source. It is wrapped in a module so that
# the guard below has a name meaning "this file's contents", and so that a
# student stub and a reference solution declaring the same module name stay
# drop-in interchangeable between the notebook and the validation suite.
if !isdefined(@__MODULE__, :Week00Toolchain)
    include(joinpath(@__DIR__, "src", "HelloWorld.jl"))
end


# --- 3. IMPORTS --------------------------------------------------------------
# Everything this meeting brings into scope. One `using` per line so each can
# be annotated and each shows up on its own line in a diff.
#
# Already imported by the root bootstrap above, listed so this block is the
# whole picture rather than most of it:
#   VLDataScienceMachineLearningPackage   the course package
#
# Standard library:
using Random            # seeded random number generation
using Statistics        # mean, std, and friends
using Test              # @test / @testset for the checks in the notebook
#
# Packages:
using UnicodePlots      # plots drawn in the terminal, no display backend needed
#
# This meeting's own source, included above. The leading dot means "a module
# defined here", as opposed to an installed package of the same name:
using .Week00Toolchain  # from the include in section 2
