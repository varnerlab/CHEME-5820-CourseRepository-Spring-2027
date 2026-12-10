"""
    load_glove_embeddings(filepath) -> Dict{String, Vector{Float32}}

Parse a GloVe text file into a dictionary mapping words to embedding vectors.
Each line of the file has the format: `word val1 val2 ... valD` where D is the
embedding dimension.
"""
function load_glove_embeddings(filepath::String)::Dict{String, Vector{Float32}}

    embeddings = Dict{String, Vector{Float32}}()
    open(filepath) do f
        for line in eachline(f)
            parts = split(line)                                      # split line into word + values
            word = String(parts[1])                                  # first element is the word
            vec = Float32.(parse.(Float64, @view parts[2:end]))      # remaining elements are the embedding vector
            embeddings[word] = vec                                   # store word → vector mapping
        end
    end

    return embeddings
end
