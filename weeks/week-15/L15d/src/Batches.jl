"""
    batch_inputs(model, data)

Return one column per batch using the frozen context embedding, five means
over the first forty minutes, and the planned feed. No realized signal from
minute forty onward or simulator label enters a decision.
"""
function batch_inputs(model, data)

    # Read the same pre-decision window with both representations -
    X = stack([ReactorJEPA.window(run, 40) for run ∈ data.runs])
    Z = ReactorJEPA.encode(model.encoder, X)
    averages = dropdims(mean(X; dims = 2); dims = 2)

    # Include the scheduled charge and rate profile known at minute 40 -
    charge = 60 .* sum(data.feeds; dims = 1) # kg from one rate in kg/s per minute
    plan = data.feeds[31:10:end, :] .* 1000 # g/s in each ten-minute block
    return Float32.(vcat(Z, averages, charge, plan))
end

"""
    outcomes(data)

Return the peak absolute deviation in K and the full-cooling flag for each
batch from the first reading after minute 30 through minute 200.
"""
function outcomes(data)

    # Include the complete operating period in the labels only -
    rows = 182:1201 # index 181 is minute 30
    peak = [maximum(abs.(r.T[rows] .- r.setpoint[rows])) for r ∈ data.runs]
    saturated = [minimum(r.valve[rows]) == 0 for r ∈ data.runs]
    return (; peak, saturated)
end

"""
    evaluate_heads(model, X, answers, sets)

Fit one inverse temperature per question on fourth batches. Return a table
of accuracy, confidence, log loss and expected calibration error on the
early holdout and on fifth batches before and after calibration.
"""
function evaluate_heads(model, X, answers, sets)

    # Use a common set of options for each comparison of a question -
    table = DataFrame()
    for (q, name) ∈ enumerate(("Noul", "Choice", "Score"))

        # Select the temperature without the fifth-batch labels -
        ids = sets.calibration
        β = fit_inverse_temperature(model, X[:, ids], answers[q, ids], q)

        # Use the same fifth batches to compare the two sets of probabilities -
        for (group, test, scale) ∈ (("early", sets.early, 1.0),
                ("fifth", sets.test, 1.0), ("calibrated fifth", sets.test, β))

            # Preserve full precision when scoring and rounding for display -
            P = answer(model, X[:, test], q; β = scale)
            truth = answers[q, test]
            scores = score_answers(P, truth)
            ece = L15dDecisions.calibration_error(P, truth)
            push!(table, (question = name, sample = group, β = scale, accuracy = scores.accuracy,
                confidence = scores.confidence, log_loss = scores.log_loss, ECE = ece))
        end
    end
    return table
end
