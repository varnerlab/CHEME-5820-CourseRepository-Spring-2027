module L3dCheckIn

using JLD2
using VLDataScienceMachineLearningPackage: checkin_case

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L3d check-in number: the mean pixel value, divided by 255, of one validation image in the
week 3 digits file, `weeks/week-03/data/mnist-digits-1000.jld2`. The session code picks the validation
image with `checkin_case(session_code, 2000)`, so every laptop prints the same number for the same
session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L3d check-in on Canvas, rounded to 3 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # load the digits file, and find the 2,000 validation images -
    data = load(joinpath(@__DIR__, "..", "..", "data", "mnist-digits-1000.jld2"))
    index_validation = findall(data["split"] .== "validation")

    # pick one validation image with the session code -
    k = index_validation[checkin_case(session_code, length(index_validation))]
    pixels = Float64.(data["images"][:, :, k])

    # return the mean pixel value of that image, divided by 255 -
    return round(sum(pixels) / length(pixels) / 255; digits = 3)
end

end
