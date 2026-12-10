module L7dCheckIn

using VLDataScienceMachineLearningPackage: checkin_case, MyMNISTHandwrittenDigitImageDataset

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L7d check-in number: the mean gray level, from `0` (black) to `1` (white), of one image
of the digit `3` in the week 7 data file `mnist-digits-1000.jld2`. The session code picks the image
with `checkin_case(session_code, 1000)`, so every laptop prints the same number for the same session
code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L7d check-in on Canvas, rounded to 4 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # pick one image of the digit 3 with the session code -
    index = checkin_case(session_code, 1000)

    # load the 1000 images of each digit, and take the picked image of the digit 3 -
    path = joinpath(@__DIR__, "..", "..", "data", "mnist-digits-1000.jld2")
    images = MyMNISTHandwrittenDigitImageDataset(path; number_of_examples = 1000)
    image = images[3][:, :, index]

    # return the mean gray level of that image -
    total = 0.0
    for value ∈ image
        total += Float64(value)
    end
    return round(total / length(image); digits = 4)
end

end
