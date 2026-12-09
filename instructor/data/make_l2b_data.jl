# instructor/data/make_l2b_data.jl
#
# Draws the two datasets of the L2b spectral clustering lab, with Xoshiro(2027):
#   weeks/week-02/L2b/data/rings.csv  300 points on two concentric rings of radius 1 and 3, 150 points
#                                      each, with Gaussian noise of standard deviation 0.1 (label 1: inner)
#   weeks/week-02/L2b/data/moons.csv  300 points on two interleaved half-moons, 150 points each, with
#                                      Gaussian noise of standard deviation 0.08 (label 1: upper moon)
# Columns: x1, x2, label. The rings are drawn first, with the same recipe as the L2a lecture figure
# (instructor/figures/make_l2a_figures.jl), so the lab rings are the rings of that figure.
#   julia --startup-file=no --project=. instructor/data/make_l2b_data.jl

include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Random, DataFrames, CSV

"""
    ring_points(rng, radius, number_of_points, noise) -> Matrix{Float64}

Draw points at random angles on a circle of the given radius, and add Gaussian noise with standard
deviation `noise` to each coordinate. Returns one point per row.
"""
function ring_points(rng, radius::Float64, number_of_points::Int, noise::Float64)::Matrix{Float64}
    points = zeros(number_of_points, 2)
    for i ∈ 1:number_of_points
        θ = 2π * rand(rng)
        points[i, 1] = radius * cos(θ) + noise * randn(rng)
        points[i, 2] = radius * sin(θ) + noise * randn(rng)
    end
    return points
end

"""
    moon_points(rng, upper, number_of_points, noise) -> Matrix{Float64}

Draw points at random angles on one half-moon, and add Gaussian noise with standard deviation `noise`
to each coordinate. The upper moon is the upper half of the unit circle; the lower moon is the lower
half of the unit circle, shifted by `(1, 0.5)`. Returns one point per row.
"""
function moon_points(rng, upper::Bool, number_of_points::Int, noise::Float64)::Matrix{Float64}
    points = zeros(number_of_points, 2)
    for i ∈ 1:number_of_points
        θ = π * rand(rng)
        if upper == true
            points[i, 1] = cos(θ) + noise * randn(rng)
            points[i, 2] = sin(θ) + noise * randn(rng)
        else
            points[i, 1] = 1.0 - cos(θ) + noise * randn(rng)
            points[i, 2] = 0.5 - sin(θ) + noise * randn(rng)
        end
    end
    return points
end

rng = Xoshiro(2027)
rings = vcat(ring_points(rng, 1.0, 150, 0.1), ring_points(rng, 3.0, 150, 0.1))
moons = vcat(moon_points(rng, true, 150, 0.08), moon_points(rng, false, 150, 0.08))
labels = vcat(fill(1, 150), fill(2, 150))

folder = joinpath(@__DIR__, "..", "..", "weeks", "week-02", "L2b", "data")
mkpath(folder)
CSV.write(joinpath(folder, "rings.csv"), DataFrame(x1 = round.(rings[:, 1]; digits = 6), x2 = round.(rings[:, 2]; digits = 6), label = labels))
CSV.write(joinpath(folder, "moons.csv"), DataFrame(x1 = round.(moons[:, 1]; digits = 6), x2 = round.(moons[:, 2]; digits = 6), label = labels))
println("wrote rings.csv and moons.csv to ", normpath(folder))
