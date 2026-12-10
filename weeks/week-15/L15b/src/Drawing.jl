"""
    draw_graph(A::AbstractMatrix; node_colors, node_labels = String[], title::String = "",
        marker_size::Real = 8) -> Plots.Plot

Draw the undirected graph whose adjacency matrix is `A`. The `spring(...)` function of the
`NetworkLayout.jl` package places the nodes: the edges pull their two end nodes together like springs,
and every pair of nodes pushes apart. The `Plots.jl` package then draws each edge as a gray line segment
and each node as a colored circle.

### Arguments
- `A::AbstractMatrix`: the symmetric `N × N` adjacency matrix, with `A[i, j] = 1` when nodes `i` and `j`
  share an edge and `0` otherwise.
- `node_colors`: one color for every node, or a vector of `N` colors, one for each node.
- `node_labels::Vector{String}`: a label to write on each node, or an empty vector for no labels.
- `title::String`: the title of the plot.
- `marker_size::Real`: the size of the node circles.

### Returns
- `Plots.Plot`: the drawing of the graph.
"""
function draw_graph(A::AbstractMatrix; node_colors, node_labels::Vector{String} = String[], title::String = "",
    marker_size::Real = 8)

    # place the nodes with a spring layout. The fixed seed gives the same drawing on every run -
    positions = spring(A; seed = 1)
    N = size(A, 1)
    x = zeros(Float64, N)
    y = zeros(Float64, N)
    for i in 1:N
        x[i] = positions[i][1]
        y[i] = positions[i][2]
    end

    # draw each edge once, as a line segment between its two end nodes -
    p = plot(; title = title, legend = false, aspect_ratio = :equal, axis = false, grid = false,
        bg = "gray95", background_color_outside = "white")
    for i in 1:N
        for j in (i + 1):N
            if A[i, j] != 0
                plot!(p, [x[i], x[j]], [y[i], y[j]]; color = :gray55, lw = 1)
            end
        end
    end

    # draw the nodes on top of the edges, and write the labels on the nodes -
    scatter!(p, x, y; markercolor = node_colors, markersize = marker_size, markerstrokewidth = 0.5)
    for i in 1:length(node_labels)
        annotate!(p, x[i], y[i], text(node_labels[i], 7))
    end
    return p
end
