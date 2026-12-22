module L16bCheckIn

using VLDataScienceMachineLearningPackage: checkin_case, ChyllaHaaseReactor
export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Use the four-digit code on the board to select a time in the reference batch.
Return the mass of newly formed polymer in kg, rounded to three decimal places.
An invalid code, including the placeholder zero, raises an ArgumentError.
"""
function checkin_number(session_code::Integer)::Float64

    # Select one ten-second reading from minute 40 through the end of the first feed -
    k = checkin_case(session_code, 301)
    p = ChyllaHaaseReactor.build_parameters(batch = 5, season = :winter, impurity = 1.2)
    run = ChyllaHaaseReactor.simulate(p; Δt_save = 1/6)
    return round(run.polymer[240 + k] - run.polymer[1]; digits = 3) # remove the initial polymer
end

end
