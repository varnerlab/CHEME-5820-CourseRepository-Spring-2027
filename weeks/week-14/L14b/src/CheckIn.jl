module L14bCheckIn

using VLDataScienceMachineLearningPackage: checkin_case, ChyllaHaaseReactor
export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Use the four-digit code on the board to select a time during the scheduled feed.
Return the reactor temperature in K, rounded to three decimal places.
An invalid code, including the placeholder zero, raises an ArgumentError.
"""
function checkin_number(session_code::Integer)::Float64

    # Choose a ten-second sample between minutes 30 and 90 of the reference recipe -
    k = checkin_case(session_code, 360)
    p = ChyllaHaaseReactor.build_parameters()
    run = ChyllaHaaseReactor.simulate(p; Δt_save = 1/6)
    return round(run.T[180 + k]; digits = 3) # skip the first 180 readings
end

end
