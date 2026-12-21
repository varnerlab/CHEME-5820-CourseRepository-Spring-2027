# Instructor-only script: builds the two data files of the L1a demo. Students never run it.
#
#   weeks/week-01/L1a/data/mnist-digits-300.jld2   the first 300 images of each digit in the week 3
#                                                  digits file, as UInt8 gray levels
#   weeks/week-01/L1a/data/nanogpt-shakespeare.jld2   the trained NanoGPT of the L13b lab, with the 65
#                                                  characters of its vocabulary in place of the corpus
#
# Week 1 ships in its own student bundle, so the demo needs its own copies. Run this script again when
# the week 3 digits file or the trained NanoGPT changes.
#
# Run from the repository root:
#   julia --startup-file=no --project=. instructor/data/make_week01_demo.jl

include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using JLD2

const WEEKS = normpath(joinpath(@__DIR__, "..", "..", "weeks"))
const TARGET = joinpath(WEEKS, "week-01", "L1a", "data")
const PER_DIGIT = 300

"""
    make_digits(source::String, target::String)

Copy the first 300 images of each digit from the digits file `source` to the smaller file `target`.
"""
function make_digits(source::String, target::String)
    file = load(source)
    keep = Int[]
    for digit ∈ 0:9
        append!(keep, findall(file["labels"] .== digit)[1:PER_DIGIT])
    end
    jldsave(target; images = file["images"][:, :, keep], labels = file["labels"][keep])
    println("wrote $(target): $(filesize(target)) bytes")
end

"""
    make_transformer(checkpoint::String, corpus::String, target::String)

Copy the trained parameters from the file `checkpoint`, with the sorted characters of the text file
`corpus`, to the file `target`.
"""
function make_transformer(checkpoint::String, corpus::String, target::String)
    model_state = load(checkpoint, "model_state")
    characters = String(sort(unique(collect(read(corpus, String)))))
    jldsave(target; model_state = model_state, characters = characters)
    println("wrote $(target): $(filesize(target)) bytes, $(length(characters)) characters")
end

mkpath(TARGET)
make_digits(joinpath(WEEKS, "week-03", "data", "mnist-digits-1000.jld2"), joinpath(TARGET, "mnist-digits-300.jld2"))
make_transformer(joinpath(WEEKS, "week-13", "L13b", "data", "nanogpt_d64_h8_l4_c128.jld2"),
    joinpath(WEEKS, "week-13", "L13b", "data", "input.txt"), joinpath(TARGET, "nanogpt-shakespeare.jld2"))
