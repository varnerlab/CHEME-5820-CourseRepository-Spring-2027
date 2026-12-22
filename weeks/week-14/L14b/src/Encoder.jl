import Flux

"""
    windows(data, train)

Return the five recorded signals from minute 30 up to minute 60, flattened
by column, and the five time averages. Standardize each input coordinate
with training batches only. A constant training coordinate maps to zero.
"""
function windows(data, train)

    # Read the same 180 samples for both representations -
    records = [ReactorWindows.readings(run, 30, 60) for run ∈ data.runs]
    averages = reduce(hcat, [vec(mean(x; dims = 2)) for x ∈ records])
    X = reduce(hcat, vec.(records))

    # Center each sensor at each time and drop constant coordinates -
    center = mean(X[:, train]; dims = 2)
    scale = std(X[:, train]; dims = 2)
    normalized = (X .- center) ./ ifelse.(scale .> 1e-8, scale, Inf)
    return Float32.(normalized), averages
end

"""
    embed_windows(model, X)

Map standardized windows (columns of X) to unit vectors. The small offset
keeps the normalization finite at zero during training.
"""
function embed_windows(model, X)

    # Divide each column by its own length -
    Z = model(X)
    return Z ./ sqrt.(sum(abs2, Z; dims = 1) .+ 1f-8)
end

"""
    train_windows(X; seed = 5820, epochs = 30)

Train on standardized windows X with two fresh noisy views per batch.
Return the encoder and the mean InfoNCE loss per epoch in natural-log units.
The number of windows must be a multiple of 40.
"""
function train_windows(X; seed = 5820, epochs = 30)

    # Start the two dense layers and the minibatch draws from a fixed seed -
    rng = Xoshiro(seed)
    init = Flux.glorot_uniform(rng)
    model = Flux.Chain(Flux.Dense(size(X, 1) => 64, tanh; init), Flux.Dense(64 => 16; init))
    optimizer = Flux.setup(Flux.Adam(0.001), model)
    history = zeros(epochs)

    # Visit each window once per pass -
    for epoch ∈ 1:epochs

        # Draw negatives from distinct batches without replacement -
        for ids ∈ Iterators.partition(randperm(rng, size(X, 2)), 40)

            # Perturb the same columns independently in standardized units -
            clean = X[:, ids]
            first_view = clean .+ 0.1f0 .* randn(rng, Float32, size(clean))
            second_view = clean .+ 0.1f0 .* randn(rng, Float32, size(clean))

            # Differentiate the student's loss through both copies of the encoder -
            value, gradient = Flux.withgradient(model) do encoder

                # Each column has exactly one partner among the candidates -
                Z = embed_windows(encoder, first_view)
                partners = embed_windows(encoder, second_view)
                L14bContrast.infonce_loss(Z, partners, 0.1f0)
            end
            Flux.update!(optimizer, model, gradient[1])
            history[epoch] += value * length(ids) / size(X, 2) # weight by the share of the epoch
        end
    end
    return model, history
end

"""
    probe_score(features, labels, train, test)

Return out-of-sample R² for one nonconstant label using the indicated
training and test columns. The denominator uses the test mean.
"""
function probe_score(features, labels, train, test)

    # Freeze the features and fit only the linear map -
    predicted = L14bContrast.linear_probe(features[:, train], labels[train], features[:, test])
    truth = labels[test]
    return 1 - sum(abs2, predicted .- truth) / sum(abs2, truth .- mean(truth))
end
