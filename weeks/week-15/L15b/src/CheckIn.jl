module L15bCheckIn

using VLDataScienceMachineLearningPackage: checkin_case
using JLD2

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L15b check-in number: the number of edges in the graphs of the MUTAG molecules in
`data/mutag.jld2`, from the first molecule through one picked molecule. A graph lists each bond twice,
once in each direction, so the number of edges is twice the number of bonds. The session code picks the
molecule with `checkin_case(session_code, 188)`, so every laptop prints the same number for the same
session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L15b check-in on Canvas.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # read the source atom of each edge and the molecule of each atom -
    path = joinpath(@__DIR__, "..", "data", "mutag.jld2")
    source = JLD2.load(path, "source")
    graph_indicator = JLD2.load(path, "graph_indicator")
    number_of_molecules = length(JLD2.load(path, "graph_labels"))

    # pick one molecule with the session code, and count the edges that start at the atoms of the
    # molecules from the first molecule through the picked molecule -
    picked = checkin_case(session_code, number_of_molecules)
    number_of_edges = 0
    for atom in source
        if graph_indicator[atom] <= picked
            number_of_edges += 1
        end
    end
    return Float64(number_of_edges)
end

end
