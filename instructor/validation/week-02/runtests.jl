# instructor/validation/week-02/runtests.jl
#
# Runs every week 2 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-02/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test

const WEEK02 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-02"))

# Run every notebook at the top level, before the test sets read its variables -
const L2A_LECTURE = run_notebook(joinpath(WEEK02, "L2a", "CHEME-5820-L2a-Lecture-SpectralClustering-Spring-2027.ipynb"))
const L2A_EXAMPLE = run_notebook(joinpath(WEEK02, "L2a", "CHEME-5820-L2a-Example-SpectralClusteringCustomers-Spring-2027.ipynb"))

@testset "L2a spectral clustering example" begin
    eigenvalues = L2A_EXAMPLE.eigenvalues
    @test issorted(eigenvalues)
    @test abs(eigenvalues[1]) < 1e-8 # the normalized Laplacian has a zero eigenvalue
    gaps = zeros(9)
    for k ∈ 1:9
        gaps[k] = eigenvalues[k + 1] - eigenvalues[k]
    end
    @test L2A_EXAMPLE.number_of_clusters == argmax(gaps) # the largest gap among the first ten eigenvalues
    @test L2A_EXAMPLE.number_of_clusters == 5 # for the shipped width σ = 0.5
    @test sort(unique(L2A_EXAMPLE.spectral_assignments)) == collect(1:5) # no empty cluster
    @test length(L2A_EXAMPLE.kmeans_assignments) == 200
    @test isfile(joinpath(WEEK02, "L2a", "figs", "Fig-TwoRings-KMeans.png"))
end
