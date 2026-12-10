module L5dCheckIn

using VLDataScienceMachineLearningPackage: checkin_case, MyUSPSHandwrittenDigitImageDataset

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L5d check-in number: the sum of the 256 pixel values of one handwritten digit image in the
week 5 data file `usps-digits.jld2`. The session code picks the image with
`checkin_case(session_code, 7291)`, so every laptop prints the same number for the same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L5d check-in on Canvas, rounded to 3 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # load the dataset: 7291 images, each a vector of 256 pixel values -
    path = joinpath(@__DIR__, "..", "..", "data", "usps-digits.jld2")
    dataset = MyUSPSHandwrittenDigitImageDataset(path)

    # pick one image with the session code -
    record = checkin_case(session_code, length(dataset.labels))

    # return the sum of the pixel values of that image -
    return round(sum(dataset.records[record]); digits = 3)
end

end
