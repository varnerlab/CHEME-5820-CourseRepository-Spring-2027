# Instructor-only script: builds weeks/week-15/L15b/data/mutag.jld2. Students never run it.
#
# Source: the MUTAG dataset of the TU Dortmund graph collection (https://chrsmrrs.github.io/datasets/),
# 188 nitroaromatic molecules labeled by their mutagenic effect on Salmonella typhimurium. The 2026 lab
# read MUTAG with TUDataset("MUTAG") from MLDatasets.jl, which downloads the files from
# https://www.chrsmrrs.com/graphkerneldatasets/MUTAG.zip. The course environment does not include
# MLDatasets, so this script activates a temporary environment with MLDatasets, GraphNeuralNetworks, and
# JLD2, and downloads the files into a temporary folder.
#
# The script saves the arrays of the MUTAG files that TUDataset("MUTAG") reads: the source and target
# atoms of each bond direction (numbered over all molecules, sorted by source), the molecule of each atom,
# the atom-type labels, the bond-type labels, and the molecule labels. It then checks that
# load_mutag(...) in weeks/week-15/L15b/src/MUTAG.jl builds the same 188 graphs as TUDataset("MUTAG").
#
# Needs a network connection. Run from the repository root:
#   julia --startup-file=no instructor/data/make_week15_mutag.jl

using Pkg
Pkg.activate(; temp = true)
Pkg.add(["MLDatasets", "GraphNeuralNetworks", "JLD2"])
ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"
using MLDatasets, GraphNeuralNetworks, JLD2

const TARGET = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-15", "L15b", "data", "mutag.jld2"))
const LOADER = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-15", "L15b", "src", "MUTAG.jl"))

"""
    make_mutag(target::String)

Download MUTAG, save its arrays to `target`, and check that the file gives the same graphs.
"""
function make_mutag(target::String)

    # download and read MUTAG into a temporary folder -
    folder = mktempdir()
    dataset = TUDataset("MUTAG"; dir = folder)

    # collect the arrays over all molecules, in the order of the MUTAG files -
    source = Int[]
    target_atoms = Int[]
    graph_indicator = Int[]
    node_labels = Int[]
    edge_labels = Int[]
    offset = 0
    for (k, g) in enumerate(dataset.graphs)
        for e in 1:length(g.edge_index[1])
            push!(source, g.edge_index[1][e] + offset)
            push!(target_atoms, g.edge_index[2][e] + offset)
            push!(edge_labels, g.edge_data.targets[e])
        end
        for i in 1:g.num_nodes
            push!(graph_indicator, k)
            push!(node_labels, g.node_data.targets[i])
        end
        offset += g.num_nodes
    end
    graph_labels = Vector{Int}(dataset.graph_data.targets)
    mkpath(dirname(target))
    jldsave(target; source = source, target = target_atoms, graph_indicator = graph_indicator,
        node_labels = node_labels, edge_labels = edge_labels, graph_labels = graph_labels)
    println("wrote $(target): $(filesize(target)) bytes")

    # check that the saved file gives the same graphs as TUDataset("MUTAG") -
    include(LOADER)
    loaded = Base.invokelatest(load_mutag, target)
    expected = mldataset2gnngraph(dataset)
    actual = mldataset2gnngraph(loaded)
    @assert length(actual) == length(expected) == 188
    @assert loaded.graph_data.targets == dataset.graph_data.targets
    for k in 1:188
        @assert actual[k].num_nodes == expected[k].num_nodes
        @assert actual[k].num_edges == expected[k].num_edges
        @assert edge_index(actual[k]) == edge_index(expected[k])
        @assert actual[k].ndata.targets == expected[k].ndata.targets
        @assert actual[k].edata.targets == expected[k].edata.targets
    end
    println("checked: 188 graphs, ", sum(g.num_nodes for g in actual), " atoms, ",
        sum(g.num_edges for g in actual), " bond directions, ", count(==(1), graph_labels), " mutagenic")
end

make_mutag(TARGET)
