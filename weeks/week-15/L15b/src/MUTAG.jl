"""
    load_mutag(path::String) -> NamedTuple

Read the MUTAG dataset of 188 nitroaromatic molecules from the file `path`, which holds the arrays of
the TU Dortmund MUTAG files. The function returns the dataset in the form that the
`TUDataset("MUTAG")` function of the `MLDatasets.jl` package returns. The `mldataset2gnngraph(...)`
function of the `GraphNeuralNetworks.jl` package therefore builds the same 188 `GNNGraph` instances from
either dataset.

### Arguments
- `path::String`: the path to `data/mutag.jld2`.

### Returns
- `NamedTuple`: the field `graphs` holds one `NamedTuple` per molecule, with the fields `num_nodes`,
  `edge_index` (the source and target atoms of each bond, listed once in each direction), `node_data`
  (the atom-type label of each atom, from `0` to `6`), and `edge_data` (the bond-type label of each
  bond, from `0` to `3`). The field `graph_data` holds the mutagenicity label of each molecule,
  `-1` or `1`, under `targets`.
"""
function load_mutag(path::String)::NamedTuple

    # read the arrays of the MUTAG files. The atoms of all 188 molecules are numbered 1 to 3,371 in one list -
    data = JLD2.load(path)
    source = data["source"]                     # the source atom of each bond direction, sorted
    target = data["target"]                     # the target atom of each bond direction
    graph_indicator = data["graph_indicator"]   # the molecule that each atom belongs to, sorted
    node_labels = data["node_labels"]           # the atom type of each atom
    edge_labels = data["edge_labels"]           # the bond type of each bond direction
    graph_labels = data["graph_labels"]         # the mutagenicity label of each molecule

    # build one graph per molecule, with its atoms renumbered from 1 -
    graphs = NamedTuple[]
    for k in 1:length(graph_labels)

        # the atoms of molecule k, and the bonds that start at those atoms -
        first_atom = searchsortedfirst(graph_indicator, k)
        last_atom = searchsortedlast(graph_indicator, k)
        first_bond = searchsortedfirst(source, first_atom)
        last_bond = searchsortedlast(source, last_atom)

        # renumber the atoms of the bonds so that the first atom of molecule k is atom 1 -
        bond_source = Int[]
        bond_target = Int[]
        for e in first_bond:last_bond
            push!(bond_source, source[e] - first_atom + 1)
            push!(bond_target, target[e] - first_atom + 1)
        end

        graph = (num_nodes = last_atom - first_atom + 1,
            edge_index = (bond_source, bond_target),
            node_data = (targets = node_labels[first_atom:last_atom],),
            edge_data = (targets = edge_labels[first_bond:last_bond],))
        push!(graphs, graph)
    end

    return (graphs = graphs, graph_data = (targets = graph_labels,))
end
