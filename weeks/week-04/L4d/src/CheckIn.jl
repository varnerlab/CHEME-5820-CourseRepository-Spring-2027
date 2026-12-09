module L4dCheckIn

using DataFrames
using VLDataScienceMachineLearningPackage: checkin_case, MyQSARBiodegradationDataset

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L4d check-in number: the first molecular descriptor, column `V1`, of one chemical in the
QSAR biodegradation dataset that `MyQSARBiodegradationDataset()` loads. The session code picks the
chemical with `checkin_case(session_code, 1055)`, so every laptop prints the same number for the same
session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L4d check-in on Canvas, rounded to 3 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # load the dataset: one row per chemical -
    dataset = MyQSARBiodegradationDataset()

    # pick one chemical with the session code -
    row = checkin_case(session_code, nrow(dataset))

    # return the first descriptor of that chemical -
    return round(dataset[row, :V1]; digits = 3)
end

end
