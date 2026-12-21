"""
    reconstruction_loss(model, batch::AbstractMatrix{<:Real}) -> Real

Compute the mean squared error between a batch of faces and the autoencoder's reconstruction of
that batch.

### Arguments
- `model`: the autoencoder, a `Flux.Chain` of the encoder and the decoder.
- `batch::AbstractMatrix{<:Real}`: the faces, one flattened face in each column.

### Returns
- `Real`: the mean squared error per pixel.
"""
function reconstruction_loss(model, batch::AbstractMatrix{<:Real})
    x_hat = model(batch); # the reconstruction of each face in the batch
    return Flux.mse(x_hat, batch);
end

"""
    train_autoencoder(X::AbstractMatrix{<:Real}, d::Int; η::Float64 = 1e-3, num_epochs::Int = 200,
        batch_size::Int = 32) -> Tuple

Build a face autoencoder with a code of size `d` and train it with the Adam optimizer, with the
same layers and training loop as the setup cell of the L11d lab. The function returns the network
at the epoch with the lowest loss, and it does not save the network to disk.

### Arguments
- `X::AbstractMatrix{<:Real}`: the faces, one flattened face of 4,096 pixels in each column.
- `d::Int`: the size of the code, the number of nodes in the bottleneck layer.
- `η::Float64`: the learning rate of the Adam optimizer (default `1e-3`).
- `num_epochs::Int`: the number of passes through the faces (default `200`).
- `batch_size::Int`: the number of faces in each mini-batch (default `32`).

### Returns
- `Tuple`: the trained autoencoder, a `Flux.Chain` of the encoder and the decoder, and the vector
  of the average loss in each epoch.
"""
function train_autoencoder(X::AbstractMatrix{<:Real}, d::Int; η::Float64 = 1e-3, num_epochs::Int = 200,
    batch_size::Int = 32)::Tuple

    # build the encoder and the decoder, with the layers of the setup cell -
    input_dim = size(X, 1); # the number of pixels in each face
    encoder = Chain(Dense(input_dim, 512, relu), Dense(512, 128, relu), Dense(128, d));
    decoder = Chain(Dense(d, 128, relu), Dense(128, 512, relu), Dense(512, input_dim, sigmoid));
    autoencoder = Chain(encoder, decoder);

    # initialize the training -
    opt_state = Flux.setup(Adam(η), autoencoder); # the state of the Adam optimizer
    loss_history = zeros(Float64, num_epochs); # the average loss in each epoch
    best_loss = Inf; # the lowest average loss so far
    best_state = deepcopy(Flux.state(autoencoder)); # the network at the epoch with the lowest loss
    N = size(X, 2); # the number of faces

    # main loop: one pass through the faces in each epoch -
    for epoch ∈ 1:num_epochs
        epoch_loss = 0.0;
        number_of_batches = 0;
        indices = random_order(N); # visit the faces in a new random order

        for start ∈ 1:batch_size:N
            stop = min(start + batch_size - 1, N);
            batch = X[:, indices[start:stop]];

            # compute the loss and its gradient with respect to the network, then take one Adam step -
            loss, grads = Flux.withgradient(reconstruction_loss, autoencoder, batch);
            Flux.update!(opt_state, autoencoder, grads[1]);
            epoch_loss += loss;
            number_of_batches += 1;
        end
        loss_history[epoch] = epoch_loss / number_of_batches;

        # keep the network with the lowest loss -
        if loss_history[epoch] < best_loss
            best_loss = loss_history[epoch];
            best_state = deepcopy(Flux.state(autoencoder));
        end
    end

    # restore the network with the lowest loss, and return it -
    Flux.loadmodel!(autoencoder, best_state);
    return (autoencoder, loss_history);
end
