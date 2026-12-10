module L10bCheckIn

using VLDataScienceMachineLearningPackage: checkin_case
using FileIO: load
using Images: Gray

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L10b check-in number: the mean gray level, from `0` (black) to `1` (white), of one of
the 300 digit images in `data/mnist`. The images are listed in the order the lab loads them: the
digits `0` to `9`, and the images of each digit sorted by file name. The session code picks the
image with `checkin_case(session_code, 300)`, so every laptop prints the same number for the same
session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L10b check-in on Canvas, rounded to 4 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # list the digit images in the order the lab loads them -
    files = String[]
    for digit ∈ 0:9
        folder = joinpath(@__DIR__, "..", "data", "mnist", string(digit))
        for name ∈ sort(readdir(folder))
            if endswith(name, ".jpg")
                push!(files, joinpath(folder, name))
            end
        end
    end

    # pick one image with the session code, and load its gray levels -
    index = checkin_case(session_code, length(files))
    image = Float64.(Gray.(load(files[index])))

    # return the mean gray level of that image -
    total = 0.0
    for value ∈ image
        total += value
    end
    return round(total / length(image); digits = 4)
end

end
