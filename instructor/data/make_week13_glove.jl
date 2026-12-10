# Instructor-only script: builds weeks/week-13/L13a/data/glove.6B.100d-reviews.txt. Students never run it.
#
# Source: the Stanford GloVe 6B file of 100-dimensional word vectors, glove.6B.100d.txt (400,000 words,
# 347 MB), in the 2026 L10b lab folder, ../CHEME-5820-Instances/Spring-2026/CHEME-5820-Labs-Spring-2026/
# labs/week-10/L10b/data/.
#
# The L13a sentiment example looks up a GloVe vector for each word of its product reviews. The script
# generates the reviews with the example's own generate_quantumbrew_reviews(...) function, splits each
# review into words with the example's own _tokenize(...) function, and keeps the lines of the GloVe file
# whose word appears in the reviews. It copies each kept line unchanged, in the order of the GloVe file,
# so that the example reads the same vector for every review word as it would from the full file.
#
# Run from the repository root:
#   julia --startup-file=no --project=. instructor/data/make_week13_glove.jl

include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using DataFrames, Random, Statistics

const L13A = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-13", "L13a"))
const SOURCE = normpath(joinpath(@__DIR__, "..", "..", "..", "CHEME-5820-Instances", "Spring-2026",
    "CHEME-5820-Labs-Spring-2026", "labs", "week-10", "L10b", "data", "glove.6B.100d.txt"))
const TARGET = joinpath(L13A, "data", "glove.6B.100d-reviews.txt")

# the example's review generator and tokenizer -
include(joinpath(L13A, "src", "Reviews.jl"))
include(joinpath(L13A, "src", "Embeddings.jl"))

"""
    make_glove_subset(source::String, target::String)

Write to `target` every line of the GloVe file `source` whose word appears in the generated reviews.
"""
function make_glove_subset(source::String, target::String)

    # the words of the generated reviews -
    reviews = generate_quantumbrew_reviews()
    words = Set{String}()
    for review in reviews.review
        for word in _tokenize(String(review))
            push!(words, word)
        end
    end

    # copy each GloVe line whose word appears in the reviews -
    kept = 0
    mkpath(dirname(target))
    open(target, "w") do io
        for line in eachline(source)
            word = first(split(line, ' '; limit = 2))
            if word in words
                println(io, line)
                kept += 1
            end
        end
    end
    println("wrote $(target): $(kept) of the $(length(words)) review words, $(filesize(target)) bytes")
end

make_glove_subset(SOURCE, TARGET)
