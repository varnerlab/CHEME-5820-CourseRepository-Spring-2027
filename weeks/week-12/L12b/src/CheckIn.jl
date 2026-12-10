module L12bCheckIn

using VLDataScienceMachineLearningPackage: checkin_case, HockinMannModel
using VLDataScienceMachineLearningPackage.HockinMannModel: HockinMann2002

export checkin_number

"""
    checkin_number(session_code::Integer) -> Float64

Compute the L12b check-in number: the peak thrombin concentration, in nM, of one of the 50 thrombin
generation curves that the lab simulates. The lab simulates the Hockin–Mann coagulation model at 50
FVIII levels, spaced evenly on a log scale from 0.5% to 100% of nominal, with a 5 pM tissue factor
trigger, from 0 to 1,200 seconds, saved every 10 seconds. The session code picks the FVIII level with
`checkin_case(session_code, 50)`, so every laptop prints the same number for the same session code.
The number does not come from the saved model `data/elman_best_model.jld2`, so a student who trains a
new Elman RNN prints the same number.

### Arguments
- `session_code::Integer`: the four-digit session code on the board, from `1000` to `9999`.

### Returns
- `Float64`: the number to type into the L12b check-in on Canvas, rounded to 2 decimals.

### Throws
- `ArgumentError`: when the session code is outside `1000` to `9999`, for example the placeholder `0`.
"""
function checkin_number(session_code::Integer)::Float64

    # pick one of the lab's 50 FVIII levels, in percent of nominal, with the session code -
    fviii_levels = 10 .^ range(log10(0.5), log10(100.0), length = 50)
    fviii_percent = fviii_levels[checkin_case(session_code, 50)]

    # simulate the thrombin generation curve at that FVIII level, with the lab's settings -
    fviii_molar = HockinMannModel.percent_nominal_to_molar(fviii_percent, :VIII)
    u0 = HockinMannModel.patient_initial_conditions(HockinMann2002; TF = 5e-12, VIII = fviii_molar)
    solution = HockinMannModel.simulate(HockinMann2002; u0 = u0, tspan = (0.0, 1200.0), saveat = 10.0)
    thrombin = HockinMannModel.total_thrombin(HockinMann2002, solution) .* 1e9 # free and bound thrombin (nM)

    # return the peak of the thrombin curve -
    peak = thrombin[1]
    for value ∈ thrombin
        if value > peak
            peak = value
        end
    end
    return round(peak; digits = 2)
end

end
