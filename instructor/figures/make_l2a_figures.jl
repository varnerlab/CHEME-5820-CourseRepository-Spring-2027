# instructor/figures/make_l2a_figures.jl
#
# Draws the two-ring figure of the L2a spectral clustering lecture:
#   weeks/week-02/L2a/figs/Fig-TwoRings-KMeans.png
# Left panel: 300 points on two concentric rings (radius 1 and 3, 150 points each, Gaussian noise
# with standard deviation 0.1), drawn with Xoshiro(2027) as the L2b ring data is.
# Right panel: the K-means clusters of the same points for K = 2.
#   julia --startup-file=no --project=. instructor/figures/make_l2a_figures.jl

include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using Random, Plots

"""
    ring_points(rng, radius, number_of_points, noise) -> Matrix{Float64}

Draw points at evenly random angles on a circle of the given radius, and add Gaussian noise with
standard deviation `noise` to each coordinate. Returns one point per row.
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

# draw the rings -
rng = Xoshiro(2027)
X = vcat(ring_points(rng, 1.0, 150, 0.1), ring_points(rng, 3.0, 150, 0.1))
ring = vcat(fill(1, 150), fill(2, 150))

# K-means with two clusters, from a seeded random start -
Random.seed!(1234)
model = build(MyNaiveKMeansClusteringAlgorithm, (K = 2, maxiter = 1000, dimension = 2,
    number_of_points = size(X, 1), ϵ = 1e-6, scale_factor = 1.0))
result = cluster(X, model)

# plot the two panels -
colors = [:navy, :darkorange]
p1 = plot(bg = "gray95", background_color_outside = "white", framestyle = :box, aspect_ratio = :equal,
    title = "Two rings", legend = false)
p2 = plot(bg = "gray95", background_color_outside = "white", framestyle = :box, aspect_ratio = :equal,
    title = "K-means, K = 2", legend = false)
for k ∈ 1:2
    index = findall(ring .== k)
    scatter!(p1, X[index, 1], X[index, 2], c = colors[k], msc = colors[k], ms = 3)
    index = findall(result.assignments .== k)
    scatter!(p2, X[index, 1], X[index, 2], c = colors[k], msc = colors[k], ms = 3)
    centroid = result.centroids[k]
    scatter!(p2, [centroid[1]], [centroid[2]], c = :black, ms = 8, markershape = :xcross)
end
xlabel!(p1, "x₁"); ylabel!(p1, "x₂"); xlabel!(p2, "x₁"); ylabel!(p2, "x₂")
figure = plot(p1, p2, layout = (1, 2), size = (1000, 480), margin = 5Plots.mm)
path = joinpath(@__DIR__, "..", "..", "weeks", "week-02", "L2a", "figs", "Fig-TwoRings-KMeans.png")
savefig(figure, path)
println("wrote ", normpath(path), "; K-means agreement with the rings: ",
    max(sum(result.assignments .== ring), sum(result.assignments .!= ring)) / 300)
