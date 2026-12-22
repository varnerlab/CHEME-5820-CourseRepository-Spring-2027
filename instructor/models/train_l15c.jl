# instructor/models/train_l15c.jl
#
# Trains the small NanoGPT reader of the L15c example on shift notes, reads every log entry with it,
# and packs the vectors of both readers in one file. Run these commands from the repository root:
#   julia --startup-file=no --project=. instructor/data/make_week15_log.jl <folder>
#   python instructor/models/export_l15c_vectors.py <folder>
#   julia --startup-file=no --project=. instructor/models/train_l15c.jl <folder>
# The vectors go to weeks/week-15/L15c/data/log-vectors.jld2.
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using CSV, DataFrames, Flux, JLD2, LinearAlgebra, NNlib, Printf, Random, Statistics

const FOLDER = ARGS[1]
const L13B = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13b"))
const L15C_DATA = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-15", "L15c", "data"))
include(joinpath(L13B, "src", "CausalAttention.jl"))
include(joinpath(L13B, "src", "DecoderBlock.jl"))
include(joinpath(L13B, "src", "NanoGPT.jl"))

const SEED = 42 # the weights and the batches
const CTX_LEN = 128 # the window, in characters
const BATCHSIZE = 32
const ITERATIONS = 3000
BLAS.set_num_threads(4) # four BLAS threads are faster than the default for these small matrices

"""
    character_ids(text::AbstractString) -> Vector{Int}

The index of each character: 1 for a line break, and 2 to 96 for the printable ASCII characters.
"""
function character_ids(text::AbstractString)::Vector{Int}
    ids = Int[]
    for c ∈ text
        push!(ids, c == '\n' ? 1 : Int(c) - 30)
    end
    return ids
end

"""
    read_entry(model::NanoGPT, entry::String) -> Vector{Float32}

The mean over the characters of an entry of the hidden vectors that enter the output layer. The entry
starts after a line break, as the first entry of a training note does.
"""
function read_entry(model::NanoGPT, entry::String)::Vector{Float32}
    ids = character_ids("\n" * entry)
    H = reshape(model.tok_emb[:, ids] .+ model.pos_emb[:, 1:length(ids)], :, length(ids), 1)
    for block ∈ model.blocks
        H = block(H)
    end
    return vec(mean(model.ln_final(H)[:, 2:end, 1]; dims = 2))
end

"""
    train_reader(ids::Vector{Int}) -> NanoGPT

Train NanoGPT to predict the next character of the shift notes.
"""
function train_reader(ids::Vector{Int})::NanoGPT
    Random.seed!(SEED)
    model = NanoGPT(96, 64, 4, 2, CTX_LEN)
    optimizer = Flux.setup(Adam(3.0f-3), model)
    total = 0.0
    for i ∈ 1:ITERATIONS
        starts = rand(1:(length(ids) - CTX_LEN), BATCHSIZE)
        X = reduce(hcat, [ids[s:(s + CTX_LEN - 1)] for s ∈ starts])
        Y = reduce(hcat, [ids[(s + 1):(s + CTX_LEN)] for s ∈ starts])
        (value, gradients) = Flux.withgradient(nanogpt_loss, model, X, Y)
        Flux.update!(optimizer, model, gradients[1])
        total += value
        if mod(i, 250) == 0
            @printf("iteration %d: loss %.3f\n", i, total / 250)
            flush(stdout)
            total = 0.0
        end
    end
    return model
end

"""
    read_npy(path::String) -> Matrix{Float32}

Read a two-dimensional Float32 array that NumPy saved in row order, and return one row as one column.
"""
function read_npy(path::String)::Matrix{Float32}
    bytes = read(path)
    header_length = Int(reinterpret(UInt16, bytes[9:10])[1])
    header = String(bytes[11:(10 + header_length)])
    if !occursin("'<f4'", header) || !occursin("'fortran_order': False", header)
        error("$(path) is not a Float32 array in row order")
    end
    shape = match(r"\((\d+), (\d+)\)", header)
    (rows, columns) = parse.(Int, shape.captures)
    return reshape(collect(reinterpret(Float32, bytes[(11 + header_length):end])), columns, rows)
end

entries = CSV.read(joinpath(L15C_DATA, "log-entries.csv"), DataFrame)
model = train_reader(character_ids(read(joinpath(FOLDER, "notes.txt"), String)))
nanogpt = reduce(hcat, [read_entry(model, String(entry)) for entry ∈ entries.entry])
pretrained = read_npy(joinpath(FOLDER, "pretrained.npy"))
size(pretrained, 2) == nrow(entries) || error("pretrained.npy does not match log-entries.csv")
JLD2.save(joinpath(L15C_DATA, "log-vectors.jld2"), "pretrained", Float16.(pretrained), "nanogpt", nanogpt,
    "nanogpt_parameters", n_parameters(model))
println("wrote the vectors of ", nrow(entries), " entries; NanoGPT has ", n_parameters(model), " parameters")
