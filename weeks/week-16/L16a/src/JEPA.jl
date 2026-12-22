# JEPA.jl
#
# The joint-embedding predictive architecture (JEPA) of the L14c example, the autoencoder that we
# compare it with, and the functions that train and measure both models.

"""
    struct MyJEPA

A JEPA for a system with controls.

### Fields
- `encoder`: maps the sensor readings `x` to the embedding `z`.
- `predictor`: maps the embedding and the control, stacked in one vector, to the change of the
  embedding over one step.
"""
struct MyJEPA{E, P}
    encoder::E
    predictor::P
end
Flux.@layer MyJEPA

"""
    build_jepa(rng::AbstractRNG; number_of_sensors::Int = 20, embedding_dimension::Int = 2,
        number_of_controls::Int = 1) -> MyJEPA

Build an untrained JEPA. The encoder and the predictor each have one hidden layer of 64 units.

### Arguments
- `rng::AbstractRNG`: the random number generator for the starting weights.
- `number_of_sensors::Int`: the number of sensor readings.
- `embedding_dimension::Int`: the number of entries of the embedding.
- `number_of_controls::Int`: the number of controls.

### Returns
- `MyJEPA`: the untrained model.
"""
function build_jepa(rng::AbstractRNG; number_of_sensors::Int = 20, embedding_dimension::Int = 2,
    number_of_controls::Int = 1)::MyJEPA
    init = Flux.glorot_uniform(rng); # draws the starting weights from rng
    encoder = Chain(
        Dense(number_of_sensors => 64, tanh; init = init),
        Dense(64 => embedding_dimension; init = init)
    );
    predictor = Chain(
        Dense(embedding_dimension + number_of_controls => 64, tanh; init = init),
        Dense(64 => embedding_dimension; init = init)
    );
    return MyJEPA(encoder, predictor)
end

"""
    predict_embedding(model::MyJEPA, Z::AbstractMatrix{Float32}, U::AbstractMatrix{Float32}) -> Matrix{Float32}

Predict the embeddings one step ahead.

### Arguments
- `model::MyJEPA`: the model.
- `Z::AbstractMatrix{Float32}`: the current embeddings, one per column.
- `U::AbstractMatrix{Float32}`: the controls during the step, one column per embedding.

### Returns
- `Matrix{Float32}`: the predicted embeddings after the step, one per column.
"""
function predict_embedding(model::MyJEPA, Z::AbstractMatrix{Float32}, U::AbstractMatrix{Float32})
    return Z .+ model.predictor(vcat(Z, U)) # the predictor gives the change of the embedding
end

"""
    spread_penalties(Z::AbstractMatrix{Float32}) -> Tuple

The two penalties that prevent collapse.

### Arguments
- `Z::AbstractMatrix{Float32}`: a batch of embeddings, one per column.

### Returns
- `Tuple`: the variance penalty, which is zero when every entry of the embedding has a standard
  deviation of at least one over the batch, and the covariance penalty, which is zero when the
  entries are uncorrelated.
"""
function spread_penalties(Z::AbstractMatrix{Float32})
    (d, B) = size(Z);
    centered = Z .- mean(Z; dims = 2);
    C = (centered * transpose(centered)) ./ Float32(B - 1); # the covariance matrix of the entries
    deviations = sqrt.(diag(C) .+ 1.0f-4); # the small number keeps the gradient finite at zero
    variance_penalty = sum(relu.(1.0f0 .- deviations)) / d;
    covariance_penalty = (sum(abs2, C) - sum(abs2, diag(C))) / d;
    return (variance_penalty, covariance_penalty)
end

"""
    jepa_loss(model::MyJEPA, X::Array{Float32,3}, U::Array{Float32,3}, λ::Float32) -> Float32

The training loss of the JEPA on a batch of windows. The model encodes the first readings of each
window, applies the predictor once per step, and compares each prediction with the embedding of the
readings at that step. The loss is the mean squared error of the predictions, plus `λ` times the
variance and covariance penalties of the first embeddings.

### Arguments
- `model::MyJEPA`: the model to train.
- `X::Array{Float32,3}`: the sensor readings, `sensors × (K + 1) × B` for `B` windows of `K` steps.
- `U::Array{Float32,3}`: the controls, `controls × K × B`.
- `λ::Float32`: the weight of the penalties. The value `0` lets the embeddings collapse.

### Returns
- `Float32`: the loss.
"""
function jepa_loss(model::MyJEPA, X::Array{Float32,3}, U::Array{Float32,3}, λ::Float32)

    # encode the first readings: the context embedding -
    (_, K, B) = size(U);
    Z = model.encoder(X[:, 1, :]);
    (variance_penalty, covariance_penalty) = spread_penalties(Z);

    # roll the embedding forward, and compare it with the target embedding at each step -
    prediction_error = 0.0f0;
    for k ∈ 1:K
        Z = predict_embedding(model, Z, U[:, k, :]);
        target = model.encoder(X[:, k + 1, :]); # the target embedding
        prediction_error += sum(abs2, Z .- target) / (K * B);
    end
    return prediction_error + λ * (variance_penalty + covariance_penalty)
end

"""
    struct MyAutoencoder

An autoencoder with the encoder of the JEPA.

### Fields
- `encoder`: maps the sensor readings `x` to the embedding `z`.
- `decoder`: maps the embedding back to the sensor readings.
"""
struct MyAutoencoder{E, D}
    encoder::E
    decoder::D
end
Flux.@layer MyAutoencoder

"""
    build_autoencoder(rng::AbstractRNG; number_of_sensors::Int = 20, embedding_dimension::Int = 2) -> MyAutoencoder

Build an untrained autoencoder. The encoder has the same layers as the encoder of the JEPA.

### Arguments
- `rng::AbstractRNG`: the random number generator for the starting weights.
- `number_of_sensors::Int`: the number of sensor readings.
- `embedding_dimension::Int`: the number of entries of the embedding.

### Returns
- `MyAutoencoder`: the untrained model.
"""
function build_autoencoder(rng::AbstractRNG; number_of_sensors::Int = 20, embedding_dimension::Int = 2)::MyAutoencoder
    init = Flux.glorot_uniform(rng); # draws the starting weights from rng
    encoder = Chain(
        Dense(number_of_sensors => 64, tanh; init = init),
        Dense(64 => embedding_dimension; init = init)
    );
    decoder = Chain(
        Dense(embedding_dimension => 64, tanh; init = init),
        Dense(64 => number_of_sensors; init = init)
    );
    return MyAutoencoder(encoder, decoder)
end

"""
    reconstruction_loss(model::MyAutoencoder, X::Array{Float32,3}, U::Array{Float32,3}, λ::Float32) -> Float32

The mean squared error of the reconstructed readings, over every reading of the windows. The
arguments `U` and `λ` are not used. They are here so that `train_model!(...)` can call both losses
in the same way.

### Arguments
- `model::MyAutoencoder`: the model to train.
- `X::Array{Float32,3}`: the sensor readings, `sensors × (K + 1) × B`.
- `U::Array{Float32,3}`: not used.
- `λ::Float32`: not used.

### Returns
- `Float32`: the loss.
"""
function reconstruction_loss(model::MyAutoencoder, X::Array{Float32,3}, U::Array{Float32,3}, λ::Float32)
    readings = reshape(X, size(X, 1), :); # one column per reading
    return sum(abs2, model.decoder(model.encoder(readings)) .- readings) / size(readings, 2)
end

"""
    cut_windows(runs::NamedTuple, K::Int) -> Tuple

Cut every run into all of its windows of `K` steps.

### Arguments
- `runs::NamedTuple`: the runs from `simulate_runs(...)`.
- `K::Int`: the number of steps in each window.

### Returns
- `Tuple`: the sensor readings, `sensors × (K + 1) × N`, and the controls, `1 × K × N`, of the `N` windows.
"""
function cut_windows(runs::NamedTuple, K::Int)::Tuple

    # initialize -
    (minutes, number_of_runs) = size(runs.controls);
    windows_per_run = minutes - K + 1;
    X = zeros(Float32, size(runs.readings, 1), K + 1, windows_per_run * number_of_runs);
    U = zeros(Float32, 1, K, windows_per_run * number_of_runs);

    # copy each window -
    n = 0;
    for r ∈ 1:number_of_runs
        for k ∈ 1:windows_per_run
            n += 1;
            X[:, :, n] = runs.readings[:, k:(k + K), r];
            U[1, :, n] = runs.controls[k:(k + K - 1), r];
        end
    end
    return (X, U)
end

"""
    train_model!(loss::Function, model, runs::NamedTuple; K::Int = 10, λ::Float32 = 1.0f0,
        epochs::Int = 60, batch_size::Int = 256, learning_rate::Float64 = 2e-3, seed::Int = 5820) -> Vector{Float64}

Train a model on windows of the runs with Adam. The function changes the weights of `model`.

### Arguments
- `loss::Function`: `jepa_loss` or `reconstruction_loss`.
- `model`: a `MyJEPA` or a `MyAutoencoder`.
- `runs::NamedTuple`: the training runs from `simulate_runs(...)`.
- `K::Int`: the number of steps in each window.
- `λ::Float32`: the weight of the variance and covariance penalties of the JEPA.
- `epochs::Int`: the number of passes through the windows.
- `batch_size::Int`: the number of windows in each gradient step.
- `learning_rate::Float64`: the learning rate.
- `seed::Int`: the seed of the batches.

### Returns
- `Vector{Float64}`: the mean loss of each epoch.
"""
function train_model!(loss::Function, model, runs::NamedTuple; K::Int = 10, λ::Float32 = 1.0f0,
    epochs::Int = 60, batch_size::Int = 256, learning_rate::Float64 = 2e-3, seed::Int = 5820)::Vector{Float64}

    # initialize -
    rng = Xoshiro(seed);
    (X, U) = cut_windows(runs, K);
    N = size(X, 3);
    optimizer = Flux.setup(Adam(learning_rate), model);
    batches_per_epoch = div(N, batch_size); # windows that do not fill a batch wait for another epoch
    history = zeros(epochs);

    # main loop -
    for epoch ∈ 1:epochs
        order = random_order(rng, N); # visit the windows in a new order
        for k ∈ 1:batches_per_epoch
            batch = order[((k - 1) * batch_size + 1):(k * batch_size)];
            (value, gradients) = Flux.withgradient(loss, model, X[:, :, batch], U[:, :, batch], λ);
            Flux.update!(optimizer, model, gradients[1]);
            history[epoch] += value / batches_per_epoch;
        end
    end
    return history
end

"""
    fit_readout(Z::Matrix{Float32}, Y::Matrix{Float64}) -> Matrix{Float64}

Fit a linear map with a constant from embeddings to measured quantities, by least squares.

### Arguments
- `Z::Matrix{Float32}`: the embeddings, one per column.
- `Y::Matrix{Float64}`: the quantities, one column per embedding.

### Returns
- `Matrix{Float64}`: the weights. The last column holds the constants.
"""
function fit_readout(Z::Matrix{Float32}, Y::Matrix{Float64})::Matrix{Float64}
    A = hcat(transpose(Float64.(Z)), ones(size(Z, 2))); # one row per example, with a column of ones
    return transpose(A \ transpose(Y))
end

"""
    apply_readout(weights::Matrix{Float64}, Z::AbstractMatrix{Float32}) -> Matrix{Float64}

Compute the measured quantities that a readout predicts from embeddings.

### Arguments
- `weights::Matrix{Float64}`: the weights from `fit_readout(...)`.
- `Z::AbstractMatrix{Float32}`: the embeddings, one per column.

### Returns
- `Matrix{Float64}`: the predicted quantities, one column per embedding.
"""
function apply_readout(weights::Matrix{Float64}, Z::AbstractMatrix{Float32})::Matrix{Float64}
    return weights[:, 1:(end - 1)] * Z .+ weights[:, end]
end

"""
    r_squared(predicted::AbstractVector{Float64}, actual::AbstractVector{Float64}) -> Float64

The fraction of the variance of `actual` that `predicted` explains.

### Arguments
- `predicted::AbstractVector{Float64}`: the predictions.
- `actual::AbstractVector{Float64}`: the true values.

### Returns
- `Float64`: one for perfect predictions, and about zero for predictions no better than the mean.
"""
function r_squared(predicted::AbstractVector{Float64}, actual::AbstractVector{Float64})::Float64
    return 1 - sum(abs2, actual .- predicted) / sum(abs2, actual .- mean(actual))
end

"""
    roll_forward(model::MyJEPA, x::Vector{Float32}, controls::Vector{Float32}) -> Matrix{Float32}

Encode one set of readings, and then apply the predictor once for each control. The function never
reads the sensors again.

### Arguments
- `model::MyJEPA`: a trained model.
- `x::Vector{Float32}`: the sensor readings at the start.
- `controls::Vector{Float32}`: the control during each step.

### Returns
- `Matrix{Float32}`: the embeddings, one column for the start and one for each step.
"""
function roll_forward(model::MyJEPA, x::Vector{Float32}, controls::Vector{Float32})::Matrix{Float32}
    z = model.encoder(reshape(x, :, 1)); # one column
    Z = zeros(Float32, size(z, 1), length(controls) + 1);
    Z[:, 1] = z;
    for k ∈ eachindex(controls)
        z = predict_embedding(model, z, reshape(controls[k:k], 1, 1));
        Z[:, k + 1] = z;
    end
    return Z
end
