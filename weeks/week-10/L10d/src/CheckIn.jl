module L10dCheckIn

using VLDataScienceMachineLearningPackage: checkin_case
using DelimitedFiles: readdlm

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L10d check-in number: the mean gray level, from `0` (black) to `1` (white), of one face
in `data/olivetti_faces.csv`. The session code picks the row of the face with
`checkin_case(session_code, 400)`, so every laptop prints the same number for the same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L10d check-in on Canvas, rounded to 4 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # pick one of the 400 faces with the session code -
    index = checkin_case(session_code, 400)

    # read the faces, one face of 4,096 pixels in each row -
    path = joinpath(@__DIR__, "..", "data", "olivetti_faces.csv")
    faces = readdlm(path, ',', Float64)

    # return the mean gray level of the picked face -
    total = 0.0
    for value ∈ faces[index, :]
        total += value
    end
    return round(total / size(faces, 2); digits = 4)
end

end
