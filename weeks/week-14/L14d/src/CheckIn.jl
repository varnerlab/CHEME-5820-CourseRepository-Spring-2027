module L14dCheckIn

using VLDataScienceMachineLearningPackage: checkin_case, ChyllaHaaseReactor
export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Use the four-digit code on the board to select a sample of the reference batch.
Return the simulated reaction heat in kW, rounded to three decimal places.
An invalid code, including the placeholder zero, raises an ArgumentError.
"""
function checkin_number(session_code::Integer)::Float64

    # Select one sample after the context window -
    k = checkin_case(session_code, 960)
    run = ChyllaHaaseReactor.simulate(ChyllaHaaseReactor.build_parameters(); Δt_save = 1/6)
    return round(run.reaction_heat[241 + k]; digits = 3) # minute 40 is entry 241
end

end
