# Shared bootstrap for CHEME 5820 Spring 2027.
#
# Weekly Include.jl files delegate here so the cloned repository and an
# extracted weekly bundle use the same root Project.toml and Manifest.toml.

import Logging # turn one Pkg warning off
import Pkg # activate the pinned course environment

# Keep the shared paths available when notebook setup files are rerun -
if !isdefined(@__MODULE__, :COURSE_ROOT)
    const COURSE_ROOT = @__DIR__ # repository root, independent of the working directory
end

if !isdefined(@__MODULE__, :COURSE_PROJECT)
    const COURSE_PROJECT = joinpath(COURSE_ROOT, "Project.toml") # pinned course project
end

# Switch projects only when the course environment is not already active -
let active_project = Base.active_project()
    if isnothing(active_project) || normpath(active_project) != normpath(COURSE_PROJECT)
        Pkg.activate(COURSE_ROOT)
    end
end

# Install and compile the course packages here, before any `using` line.
# In a VS Code notebook on Julia 1.12, a compile started by `using` crashes when
# it prints its progress. A compile run by Pkg does not. When nothing is missing,
# this check takes about 1.5 s.
#
# Julia 1.12, the oldest version that the course supports, wrote the Manifest.toml file. The
# package versions in the file also work with later versions of Julia, but Pkg then prints a
# warning about the difference. We turn warnings off during the check. Errors still appear.
Logging.disable_logging(Logging.Warn)
try
    Pkg.instantiate()
finally
    Logging.disable_logging(Logging.BelowMinLevel) # every message is on again
end

using VLDataScienceMachineLearningPackage # exported course models and algorithms

# Mark completion only after activation and imports succeed, so a failed setup
# can be retried by any lecture or lab in this module.
if !isdefined(@__MODULE__, :COURSE_BOOTSTRAP_LOADED)
    const COURSE_BOOTSTRAP_LOADED = true
end
