# Extend the heated-tank loss to S4 windows and planned monomer feeds.
"""
    learning_data(data, indices)

Collect nine 40-minute windows and eight feed intervals for each selected
batch. The last dimension indexes batches. No hidden variables enter the fit.
"""
function learning_data(data, indices)

    # Window one ends at minute 40, window nine at minute 200 -
    X = zeros(Float32, 5, 40, 9, length(indices))
    U = zeros(Float32, 5, 8, length(indices))

    # Keep the predictor inputs apart from the future sensor windows -
    for (j, i) ∈ enumerate(indices)

        # Assign the controls once per batch -
        U[:, :, j] = ReactorJEPA.controls(data.feeds[:, i])

        # Only the first window supplies the initial condition -
        for k ∈ 1:9

            # Successive windows overlap by twenty minutes -
            X[:, :, k, j] = ReactorJEPA.window(data.runs[i], 20 + 20k)
        end
    end
    return (; X, U)
end

"""
    jepa_loss(model, X, U)

Return the mean eight-step prediction loss plus the variance and covariance
penalties over all encoded windows. X and U follow learning_data. At least
two batches are needed to estimate the covariance.
"""
function jepa_loss(model, X, U)

    # One shared encoder for all context and target windows -
    B = size(U, 3)
    all_windows = ReactorJEPA.encode(model.encoder, reshape(X, 5, 40, 9B))
    centered = all_windows .- mean(all_windows; dims = 2)
    C = centered * transpose(centered) ./ (9B - 1) # sample covariance of 9B columns

    # Advance from the context once, using each later window only as a target -
    targets = reshape(all_windows, 8, 9, B)
    Z = targets[:, 1, :]
    error = 0f0
    for k ∈ 1:8

        # Use the predicted state at the next step, even during training -
        Z = model.predictor(vcat(Z, U[:, k, :]))
        error += L14dLoss.prediction_loss(Z, targets[:, k + 1, :]) / 8
    end
    return error + 5f0 * L14dLoss.variance_penalty(C) + L14dLoss.covariance_penalty(C)
end

"""
    fit_jepa!(model, training; steps = 400)

Update the encoder and predictor with groups of 16 batches from learning_data.
Return one loss per Adam step. The physical readout stays fixed.
"""
function fit_jepa!(model, training; steps = 400)

    # Select the two trainable parts of the model -
    pair = (; model.encoder, model.predictor)
    optimizer = Flux.setup(Flux.Adam(0.003), pair)
    history = zeros(steps)
    rng = Xoshiro(1404)

    # Sample whole trajectories to preserve the order of controls -
    for step ∈ 1:steps

        # Evaluate the student's three functions and differentiate through the encoder -
        ids = rand(rng, axes(training.U, 3), 16)
        value, grad = Flux.withgradient(jepa_loss, pair, training.X[:, :, :, ids], training.U[:, :, ids])
        Flux.update!(optimizer, pair, grad[1])
        history[step] = value
    end
    return history
end

"""
    forecast_states(model, data)

Return predicted embeddings for the eight intervals, given the context
and the controls from learning_data. No target window is read here.
"""
function forecast_states(model, data)

    # Use only the window that ends at minute 40 -
    start = ReactorJEPA.encode(model.encoder, data.X[:, :, 1, :])
    return ReactorJEPA.roll(model, start, data.U)
end

"""
    fit_readout!(model, Z, Y; steps = 800)

Fit the readout on frozen predictions Z and simulator labels Y from targets.
Minimize squared error after scaling heat and mass and compressing large peaks.
"""
function fit_readout!(model, Z, Y; steps = 800)

    # Put the four targets on comparable scales -
    X = reshape(Z, 8, :)
    labels = Float32.(reshape(Y, 4, :))
    labels[1, :] ./= 5 # heat in units of 5 kW
    labels[3, :] ./= 40 # polymer in units of 40 kg
    labels[4, :] = log1p.(labels[4, :]) # log of one plus the peak in K

    # Fit only the physical readout to the labeled training batches -
    optimizer = Flux.setup(Flux.Adam(0.005), model.readout)
    rng = Xoshiro(1405)
    for step ∈ 1:steps

        # Draw time points from the frozen trajectories -
        ids = rand(rng, axes(X, 2), 128)
        grad = Flux.gradient(model.readout) do readout

            # Average the squared residuals of the scaled targets -
            mean(abs2, readout(X[:, ids]) .- labels[:, ids])
        end
        Flux.update!(optimizer, model.readout, grad[1])
    end
    return model
end
