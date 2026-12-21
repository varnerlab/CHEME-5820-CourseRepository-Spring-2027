# instructor/validation/test_bootstrap.jl
# Run without --project, so the test also shows that Include.jl activates the root environment.
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
include(joinpath(@__DIR__, "..", "..", "Include.jl")) # a student reruns the setup cell
using Test

@testset "root bootstrap" begin
    root = normpath(joinpath(@__DIR__, "..", ".."))
    @test realpath(COURSE_ROOT) == realpath(root) # realpath drops the trailing slash that joinpath(..., "..") leaves
    @test normpath(Base.active_project()) == normpath(joinpath(root, "Project.toml"))
    @test COURSE_BOOTSTRAP_LOADED
    @test isdefined(Main, :VLDataScienceMachineLearningPackage)
end

@testset "environment pins" begin
    project = Pkg.TOML.parsefile(COURSE_PROJECT)
    @test !haskey(project["deps"], "FredAPI") # the CHEME 5800 economic-data lab is not in this course
    @test project["compat"]["julia"] == "1.12" # the oldest version that the course supports

    # Only Julia 1.12 may write Manifest.toml. A file that Julia 1.13 writes does not load in 1.12,
    # but a file that 1.12 writes loads in 1.12 and in later versions.
    manifest = Pkg.TOML.parsefile(joinpath(COURSE_ROOT, "Manifest.toml"))
    @test startswith(manifest["julia_version"], "1.12.")
end
