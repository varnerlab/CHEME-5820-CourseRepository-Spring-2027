module L2dCheckIn

using VLDataScienceMachineLearningPackage: MyHeartDiseaseClinicalDataset, checkin_case

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L2d check-in number: the platelet count of one patient in the heart failure dataset, in
thousands of platelets per microliter (`platelets` divided by 1000). The session code picks the
patient's row with `checkin_case(session_code, 299)`, so every laptop prints the same number for the
same session code.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L2d check-in on Canvas, rounded to 3 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # load the 299 patients, and pick one row with the session code -
    dataset = MyHeartDiseaseClinicalDataset()
    row = checkin_case(session_code, size(dataset, 1))

    # return that patient's platelet count, in thousands per microliter -
    return round(dataset[row, :platelets] / 1000; digits = 3)
end

end
