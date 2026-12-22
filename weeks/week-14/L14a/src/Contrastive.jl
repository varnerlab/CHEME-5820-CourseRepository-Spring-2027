# Contrastive.jl
#
# The functions of the L14a example: altered copies of digit images, the encoder, the two
# training losses, the training loop, and the measurements of the trained embeddings.

"""
    altered_copies(rng::AbstractRNG, images::Array{Float32,3}; max_shift::Int = 3, patch::Int = 8,
        noise::Float32 = 0.1f0) -> Matrix{Float32}

Make one altered copy of each image. Each copy is shifted by up to `max_shift` pixels in each
direction, loses one square patch of `patch × patch` pixels, and gets random noise on every pixel.

### Arguments
- `rng::AbstractRNG`: the random number generator.
- `images::Array{Float32,3}`: the images, `28 × 28 × B`, with pixel values between 0 and 1.
- `max_shift::Int`: the largest shift, in pixels.
- `patch::Int`: the side length of the erased square, in pixels. The value `0` erases nothing.
- `noise::Float32`: the standard deviation of the pixel noise.

### Returns
- `Matrix{Float32}`: the altered copies, `784 × B`, one flattened image per column.
"""
function altered_copies(rng::AbstractRNG, images::Array{Float32,3}; max_shift::Int = 3, patch::Int = 8,
    noise::Float32 = 0.1f0)::Matrix{Float32}

    # initialize -
    (height, width, B) = size(images);
    copies = zeros(Float32, height, width, B);

    for b ∈ 1:B

        # shift the image; pixels that come from outside the image stay black -
        row_shift = rand(rng, -max_shift:max_shift);
        column_shift = rand(rng, -max_shift:max_shift);
        for j ∈ 1:width
            for i ∈ 1:height
                source_i = i - row_shift;
                source_j = j - column_shift;
                if 1 <= source_i <= height && 1 <= source_j <= width
                    copies[i, j, b] = images[source_i, source_j, b];
                end
            end
        end

        # erase one square patch at a random position -
        if patch > 0
            top = rand(rng, 1:(height - patch + 1));
            left = rand(rng, 1:(width - patch + 1));
            copies[top:(top + patch - 1), left:(left + patch - 1), b] .= 0.0f0;
        end
    end

    # add noise to every pixel -
    copies .+= noise .* randn(rng, Float32, height, width, B);
    return reshape(copies, height * width, B)
end

"""
    build_encoder(rng::AbstractRNG; embedding_dimension::Int = 32) -> Chain

Build an untrained feedforward encoder that maps a flattened `28 × 28` image to an embedding.

### Arguments
- `rng::AbstractRNG`: the random number generator for the starting weights.
- `embedding_dimension::Int`: the number of entries of the embedding.

### Returns
- `Chain`: the encoder, with layers `784 → 256 → 128 → embedding_dimension`.
"""
function build_encoder(rng::AbstractRNG; embedding_dimension::Int = 32)::Chain
    init = Flux.glorot_uniform(rng); # draws the starting weights from rng
    return Chain(
        Dense(784 => 256, relu; init = init),
        Dense(256 => 128, relu; init = init),
        Dense(128 => embedding_dimension; init = init)
    )
end

"""
    embed(encoder, X::AbstractMatrix{Float32}) -> Matrix{Float32}

Compute the embedding of each column of `X`, and scale each embedding to length one.

### Arguments
- `encoder`: a model that maps `784 × B` images to `d × B` embeddings.
- `X::AbstractMatrix{Float32}`: the flattened images, one per column.

### Returns
- `Matrix{Float32}`: the embeddings, `d × B`. Each column has length one.
"""
function embed(encoder, X::AbstractMatrix{Float32})
    Z = encoder(X);
    lengths = sqrt.(sum(abs2, Z; dims = 1) .+ 1.0f-8); # the small number avoids a division by zero
    return Z ./ lengths
end

"""
    alignment_loss(encoder, X::Matrix{Float32}, X⁺::Matrix{Float32}, τ::Float32) -> Float32

The mean squared distance between the two embeddings of each positive pair. This loss has no
negatives, and does not use the temperature `τ`, which is an argument only so that
`train_encoder(...)` can call both losses in the same way.

### Arguments
- `encoder`: the encoder to train.
- `X::Matrix{Float32}`: the first altered copy of each image, `784 × B`.
- `X⁺::Matrix{Float32}`: the second altered copy of each image, in the same order.
- `τ::Float32`: the temperature. Not used.

### Returns
- `Float32`: the loss.
"""
function alignment_loss(encoder, X::Matrix{Float32}, X⁺::Matrix{Float32}, τ::Float32)
    Z = embed(encoder, X);
    Z⁺ = embed(encoder, X⁺);
    return sum(abs2, Z .- Z⁺) / size(X, 2)
end

"""
    infonce_loss(encoder, X::Matrix{Float32}, X⁺::Matrix{Float32}, τ::Float32) -> Float32

The InfoNCE loss. Copy `i` in `X` must pick its partner, copy `i` in `X⁺`, out of all the copies
in `X⁺`. The other `B - 1` copies in `X⁺` are the negatives.

### Arguments
- `encoder`: the encoder to train.
- `X::Matrix{Float32}`: the first altered copy of each image, `784 × B`.
- `X⁺::Matrix{Float32}`: the second altered copy of each image, in the same order.
- `τ::Float32`: the temperature.

### Returns
- `Float32`: the loss. An encoder that guesses at random has a loss of about `log(B)`.
"""
function infonce_loss(encoder, X::Matrix{Float32}, X⁺::Matrix{Float32}, τ::Float32)
    Z = embed(encoder, X);
    Z⁺ = embed(encoder, X⁺);
    S = (transpose(Z⁺) * Z) ./ τ; # entry (j, i) compares copy j in X⁺ with copy i in X
    log_probabilities = logsoftmax(S; dims = 1); # each column is one choice among B copies
    return -mean(diag(log_probabilities)) # the partner of copy i is in row i
end

"""
    train_encoder(loss::Function, images::Array{Float32,3}; τ::Float32 = 0.2f0, epochs::Int = 40,
        batch_size::Int = 256, learning_rate::Float64 = 1e-3, seed::Int = 5820) -> Tuple

Train an encoder on pairs of altered copies. The function never sees a digit label.

### Arguments
- `loss::Function`: either `alignment_loss` or `infonce_loss`.
- `images::Array{Float32,3}`: the training images, `28 × 28 × N`.
- `τ::Float32`: the temperature of the InfoNCE loss.
- `epochs::Int`: the number of passes through the images.
- `batch_size::Int`: the number of positive pairs in each gradient step.
- `learning_rate::Float64`: the learning rate of Adam.
- `seed::Int`: the seed of the starting weights, the batches, and the altered copies.

### Returns
- `Tuple`: the trained encoder, and the mean loss of each epoch as a `Vector{Float64}`.
"""
function train_encoder(loss::Function, images::Array{Float32,3}; τ::Float32 = 0.2f0, epochs::Int = 40,
    batch_size::Int = 256, learning_rate::Float64 = 1e-3, seed::Int = 5820)::Tuple

    # initialize -
    rng = Xoshiro(seed);
    encoder = build_encoder(rng);
    optimizer = Flux.setup(Adam(learning_rate), encoder);
    N = size(images, 3);
    batches_per_epoch = div(N, batch_size); # images that do not fill a batch wait for another epoch
    history = zeros(epochs);

    for epoch ∈ 1:epochs
        order = random_order(rng, N); # visit the images in a new order
        for k ∈ 1:batches_per_epoch

            # make two altered copies of each image in the batch -
            batch = images[:, :, order[((k - 1) * batch_size + 1):(k * batch_size)]];
            X = altered_copies(rng, batch);
            X⁺ = altered_copies(rng, batch);

            # take one gradient step -
            (value, gradients) = Flux.withgradient(loss, encoder, X, X⁺, τ);
            Flux.update!(optimizer, encoder, gradients[1]);
            history[epoch] += value / batches_per_epoch;
        end
    end
    return (encoder, history)
end

"""
    mean_similarity(Z::Matrix{Float32}) -> Float64

The mean cosine similarity over all pairs of different columns of `Z`. The value is close to one
when an encoder has collapsed.

### Arguments
- `Z::Matrix{Float32}`: embeddings of length one, one per column.

### Returns
- `Float64`: the mean cosine similarity.
"""
function mean_similarity(Z::Matrix{Float32})::Float64
    N = size(Z, 2);
    S = transpose(Z) * Z; # the similarity of every pair of columns
    return (sum(Float64, S) - sum(Float64, diag(S))) / (N * (N - 1)) # leave out each column with itself
end

"""
    nearest_neighbor_accuracy(Z::Matrix{Float32}, labels::Vector{Int}, Z_labeled::Matrix{Float32},
        labels_labeled::Vector{Int}) -> Float64

Give each column of `Z` the label of the most similar labeled column, and return the fraction of
correct labels.

### Arguments
- `Z::Matrix{Float32}`: the test vectors, each of length one, one per column.
- `labels::Vector{Int}`: the true labels of the test vectors.
- `Z_labeled::Matrix{Float32}`: the labeled vectors, each of length one, one per column.
- `labels_labeled::Vector{Int}`: the labels of the labeled vectors.

### Returns
- `Float64`: the fraction of test vectors with the correct label.
"""
function nearest_neighbor_accuracy(Z::Matrix{Float32}, labels::Vector{Int}, Z_labeled::Matrix{Float32},
    labels_labeled::Vector{Int})::Float64

    S = transpose(Z_labeled) * Z; # the similarity of every labeled vector with every test vector
    correct = 0;
    for i ∈ eachindex(labels)
        nearest = argmax(S[:, i]); # the most similar labeled vector
        if labels_labeled[nearest] == labels[i]
            correct += 1;
        end
    end
    return correct / length(labels)
end

"""
    unit_columns(X::Matrix{Float32}) -> Matrix{Float32}

Scale each column of `X` to length one, so that raw images can be compared by cosine similarity.

### Arguments
- `X::Matrix{Float32}`: the vectors, one per column.

### Returns
- `Matrix{Float32}`: the scaled vectors.
"""
function unit_columns(X::Matrix{Float32})::Matrix{Float32}
    return X ./ sqrt.(sum(abs2, X; dims = 1) .+ 1.0f-8)
end

"""
    nearest_columns(z::Vector{Float32}, Z::Matrix{Float32}, k::Int) -> Vector{Int}

Find the `k` columns of `Z` that are most similar to the vector `z`.

### Arguments
- `z::Vector{Float32}`: a vector of length one.
- `Z::Matrix{Float32}`: the vectors to search, each of length one, one per column.
- `k::Int`: the number of columns to return.

### Returns
- `Vector{Int}`: the numbers of the `k` most similar columns, the most similar one first.
"""
function nearest_columns(z::Vector{Float32}, Z::Matrix{Float32}, k::Int)::Vector{Int}
    similarities = transpose(Z) * z;
    return sortperm(similarities; rev = true)[1:k]
end
