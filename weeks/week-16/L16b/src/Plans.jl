"""
    pump_patterns()

List all sixteen-block on/off patterns with nine active blocks. The first
element of each pattern controls minutes 40 to 50 of the batch.
"""
function pump_patterns()

    # Each bit is one pump setting. The least significant bit comes first -
    codes = 0:(2^16 - 1)
    return [digits(i; base = 2, pad = 16) for i ∈ codes if count_ones(i) == 9]
end

"""
    predict_plans(model, record, schedules)

Roll the frozen L14d predictor forward under each candidate schedule. The
record contains only the first forty minutes of the run. Return predicted
physical quantities with dimensions output × interval × schedule.
"""
function predict_plans(model, record, schedules)

    # Encode the observed context once, then reuse it in every column -
    X = reshape(ReactorJEPA.window(record, 40), 5, 40, 1)
    Z = ReactorJEPA.encode(model.encoder, X)
    initial = repeat(Z, 1, length(schedules))

    # Advance the common starting point using just the clock and planned feed -
    controls = stack(ReactorJEPA.controls.(schedules))
    return ReactorJEPA.decode(model, ReactorJEPA.roll(model, initial, controls))
end

"""
    check_plan(p, feed)

Run the simulator for a complete batch with the given minute rates (kg/s).
Return the early consumption score in kg, the peak absolute deviation in K,
its signed value in K and time in minutes, and the eight interval peaks in K.
"""
function check_plan(p, feed)

    # Evaluate the same eight endpoints used for planning -
    run = ChyllaHaaseReactor.simulate(p; feed_schedule = feed, Δt_save = 1/6)
    Y = ReactorJEPA.targets(run)
    score = L16bPlanning.early_mass(Y[3, :], feed) # third row is new polymer in kg

    # Check every reading after heat-up, including those before minute 40 -
    rows = 182:length(run.T) # time zero is row 1, minute 30 is row 181
    error = run.T[rows] .- run.setpoint[rows]
    peak, i = findmax(abs.(error))
    return (; score, peak, deviation = error[i], minute = run.minutes[rows[i]], intervals = Y[4, :])
end
