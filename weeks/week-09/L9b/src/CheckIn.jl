module L9bCheckIn

using VLDataScienceMachineLearningPackage: checkin_case

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L9b check-in number: the position in the corpus `data/chemistry-corpus.txt` where one
word first appears, counting the words of the corpus from 1. The words of the corpus are its lines in
lowercase, split on spaces. The session code picks the word with `checkin_case(session_code, V)` from
the sorted list of the `V` different words, so every laptop prints the same number for the same session
code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L9b check-in on Canvas.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # read the words of the corpus, in lowercase -
    path = joinpath(@__DIR__, "..", "data", "chemistry-corpus.txt")
    words = String[]
    for line in readlines(path)
        for word in split(lowercase(line))
            push!(words, String(word))
        end
    end

    # pick one of the different words with the session code -
    vocabulary = sort(unique(words))
    picked = vocabulary[checkin_case(session_code, length(vocabulary))]

    # find where the picked word first appears, counting the words of the corpus from 1 -
    position = 0
    for i ∈ eachindex(words)
        if words[i] == picked
            position = i
            break
        end
    end
    return Float64(position)
end

end
