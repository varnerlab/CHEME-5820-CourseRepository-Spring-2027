module L15dCheckIn

using VLDataScienceMachineLearningPackage: checkin_case, ChyllaHaaseReactor
export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Use the four-digit code on the board to select a reading in the fifth batch.
Return the valve position in percent, rounded to three decimal places.
An invalid code, including the placeholder zero, raises an ArgumentError.
"""
function checkin_number(session_code::Integer)::Float64

    # Sample the reference recipe during the first feed interval -
    k = checkin_case(session_code, 360)
    p = ChyllaHaaseReactor.build_parameters(batch = 5)
    run = ChyllaHaaseReactor.simulate(p; Δt_save = 1/6)
    return round(run.valve[180 + k]; digits = 3) # minute 30 through minute 90, excluding minute 90
end

end
