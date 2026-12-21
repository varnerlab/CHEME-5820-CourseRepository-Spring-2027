# Setup for CHEME 5820 Spring 2027.
#
# Open a terminal in the folder that holds this file, and run:
#
#     julia Setup.jl
#
# Run the file once for each copy of the course materials, and again after you update Julia.
# It works with Julia 1.12 and later versions, and it does three things:
#
#   1. PACKAGES   download and compile the course packages
#   2. KERNEL     add the notebook kernel named "Julia (CHEME 5820)"
#   3. CHECK      print SETUP-OK and the version of Julia


# --- 1. PACKAGES -------------------------------------------------------------
# The root Include.jl installs the packages and loads the course package. The first run
# on a computer takes several minutes.
include(joinpath(@__DIR__, "Include.jl"))


# --- 2. KERNEL ---------------------------------------------------------------
import IJulia # connects Julia to Jupyter notebooks

"""
    find_julia_command() -> String

Return the command that starts Julia on this computer.

A notebook kernel that uses the terminal's `julia` command always starts the installed version, so
the kernel keeps working after a Julia update. If the terminal has no `julia` command, this function
prints a warning and returns the path of the Julia program that runs this file.

### Returns
- `String`: the full path of the command, or `julia` on Windows.
"""
function find_julia_command()::String

    # On Windows, the installer adds julia as an app alias, which has no ordinary file path -
    if Sys.iswindows()
        return "julia"
    end

    path = Sys.which("julia") # the full path of the terminal's julia command
    if isnothing(path)
        path = joinpath(Sys.BINDIR, "julia")
        @warn "The terminal has no julia command, so the notebook kernel uses $(path). Run Setup.jl again after you update Julia."
    end

    return path
end

# The option --project=@. finds the course packages from the folder of the notebook -
julia_command = find_julia_command();
IJulia.installkernel("Julia (CHEME 5820)", "--project=@."; julia = `$(julia_command)`,
    specname = "julia-cheme5820", displayname = "Julia (CHEME 5820)")


# --- 3. CHECK ----------------------------------------------------------------
println("SETUP-OK: Julia $(VERSION)")
