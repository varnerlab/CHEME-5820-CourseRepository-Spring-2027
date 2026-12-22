module L13dCheckIn

using VLDataScienceMachineLearningPackage: checkin_case
import JLD2
export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Use the four-digit code on the board to select one simulated batch.
Return the mass of monomer delivered in kg, rounded to three decimal places.
An invalid code, including the placeholder zero, raises an ArgumentError.
"""
function checkin_number(session_code::Integer)::Float64

    # Select the feed schedule from the saved batch records -
    i = checkin_case(session_code, 60)
    feeds = JLD2.load(joinpath(@__DIR__, "..", "data", "l13d_runs.jld2"), "feeds")

    # Integrate the rate held over each minute -
    return round(60 * sum(feeds[i]); digits = 3) # 60 seconds per rate in kg/s
end

end
