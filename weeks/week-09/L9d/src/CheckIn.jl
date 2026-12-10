module L9dCheckIn

using VLDataScienceMachineLearningPackage: checkin_case

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L9d check-in number: the number of words in the corpus `data/chemistry-corpus.txt`
from its first sentence through one picked sentence. The sentences are the nonempty lines of the
corpus. The session code picks the sentence with `checkin_case(session_code, N)`, where `N` is the
number of sentences, so every laptop prints the same number for the same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L9d check-in on Canvas.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # read the sentences of the corpus, the nonempty lines -
    path = joinpath(@__DIR__, "..", "data", "chemistry-corpus.txt")
    sentences = String[]
    for line in readlines(path)
        if !isempty(line)
            push!(sentences, line)
        end
    end

    # pick one sentence with the session code, and count the words from the first sentence through
    # the picked sentence -
    picked = checkin_case(session_code, length(sentences))
    number_of_words = 0
    for i ∈ 1:picked
        number_of_words += length(split(sentences[i]))
    end
    return Float64(number_of_words)
end

end
