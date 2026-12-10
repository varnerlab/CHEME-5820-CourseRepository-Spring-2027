module L7bCheckIn

using VLDataScienceMachineLearningPackage: checkin_case, MyUSPSHandwrittenDigitImageDataset

export checkin_number

"""
    checkin_number(session_code::Integer) -> Int64

Compute the L7b check-in number: the number of the 256 pixel values of one handwritten digit image in
the week 7 data file `usps-digits.jld2` that are greater than `0`. Task 1 of the lab sets these pixels
to `1`. The session code picks the image with `checkin_case(session_code, 7291)`, so every laptop
prints the same number for the same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Int64`: the number to type into the L7b check-in on Canvas.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Int64

    # load the dataset: 7291 images, each a vector of 256 pixel values -
    path = joinpath(@__DIR__, "..", "..", "data", "usps-digits.jld2")
    dataset = MyUSPSHandwrittenDigitImageDataset(path)

    # pick one image with the session code -
    record = dataset.records[checkin_case(session_code, length(dataset.labels))]

    # count the pixel values greater than 0 -
    number_of_pixels_on = 0
    for value ∈ record
        if (value > 0)
            number_of_pixels_on += 1
        end
    end

    # return -
    return number_of_pixels_on
end

end
