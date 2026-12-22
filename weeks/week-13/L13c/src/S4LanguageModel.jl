# L13c: a character-level language model built from diagonal state space (S4) layers.
#
# This file is supplied: you do not change it. The model copies the NanoGPT of the L13b lab, block
# for block, with one change: each block reads the past through a diagonal state space layer
# instead of causal attention. The layer is causal by construction and keeps track of time, so the
# model has no position embedding. Both models have about the same number of parameters, so the
# example notebook can compare them by validation loss and by samples.
#
# Arrays have the layout of NanoGPT: token ids are (time, batch), and hidden states are
# (channels, time, batch).
module L13cS4LanguageModel

using VLDataScienceMachineLearningPackage # MyDiagonalStateSpaceLayer and its build(...) method
using Flux # Dense, Chain, LayerNorm, gelu, logitcrossentropy, onehotbatch, and trainables
using Random # AbstractRNG
using Statistics # mean

# the types and functions that the notebook calls -
export S4Block, S4LanguageModel, s4lm_loss, n_parameters, generate, generate_with_recurrence, validation_loss, loss_after_context;

"""
    S4Block

One block of the S4 language model: the pre-normalized block of NanoGPT, with a diagonal state
space layer, a GELU, and a channel-mixing map in place of causal attention:

    Y = X + mix(gelu(memory(ln1(X)))),    Z = Y + ffn(ln2(Y))

### Fields
- `ln1::LayerNorm`: the normalization before the state space layer.
- `memory::MyDiagonalStateSpaceLayer{Float32}`: the state space layer, one model per channel.
- `mix::Dense`: the map that mixes the channels after the GELU.
- `ln2::LayerNorm`: the normalization before the feedforward network.
- `ffn::Chain`: the feedforward network applied at every step, as in NanoGPT.
"""
struct S4Block
    ln1::LayerNorm
    memory::MyDiagonalStateSpaceLayer{Float32}
    mix::Dense
    ln2::LayerNorm
    ffn::Chain
end
Flux.@layer S4Block

"""
    S4Block(d_model::Int, modes::Int, d_ff::Int; rng::AbstractRNG) -> S4Block

Build one block. The state space layer has `d_model` channels of `modes` complex modes each, with
steps that start between `0.001` and `0.1`, the S4 default for text.

### Arguments
- `d_model::Int`: the number of channels.
- `modes::Int`: the number of complex modes of each channel.
- `d_ff::Int`: the hidden width of the feedforward network.
- `rng::AbstractRNG`: the random number generator.

### Returns
An `S4Block`.
"""
function S4Block(d_model::Int, modes::Int, d_ff::Int; rng::AbstractRNG)::S4Block
    memory = build(MyDiagonalStateSpaceLayer, (channels = d_model, modes = modes, Δ_min = 0.001, Δ_max = 0.1, rng = rng, precision = Float32)); # the state space layer
    mix = Dense(d_model => d_model; init = Flux.glorot_uniform(rng)); # the channel-mixing map
    ffn = Chain(Dense(d_model => d_ff, gelu; init = Flux.glorot_uniform(rng)), Dense(d_ff => d_model; init = Flux.glorot_uniform(rng))); # the feedforward network
    return S4Block(LayerNorm(d_model), memory, mix, LayerNorm(d_model), ffn);
end

"""
    (block::S4Block)(X::AbstractArray{Float32,3}) -> Array{Float32,3}

Apply one block to the hidden states `X`.

### Arguments
- `X::AbstractArray{Float32,3}`: the hidden states, size `(d_model, time, batch)`.

### Returns
The new hidden states, the same size as `X`.
"""
function (block::S4Block)(X::AbstractArray{Float32,3})
    Y = X .+ block.mix(gelu.(block.memory(block.ln1(X)))); # read the past through the state space layer
    return Y .+ block.ffn(block.ln2(Y)); # then the feedforward network at every step
end

"""
    S4LanguageModel

A character-level language model: a token embedding, a stack of `S4Block`s, a final
normalization, and a linear map to the logits of the next character.

### Fields
- `tok_emb::Matrix{Float32}`: the embedding of each character, size `(d_model, vocabulary)`.
- `blocks::Vector{S4Block}`: the stacked blocks.
- `ln_final::LayerNorm`: the normalization before the output map.
- `lm_head::Dense`: the map from the hidden state to the logits, with no bias.
- `ctx_len::Int`: the number of past characters that `generate(...)` feeds the model.
"""
struct S4LanguageModel
    tok_emb::Matrix{Float32}
    blocks::Vector{S4Block}
    ln_final::LayerNorm
    lm_head::Dense
    ctx_len::Int
end
Flux.@layer S4LanguageModel trainable = (tok_emb, blocks, ln_final, lm_head)

"""
    S4LanguageModel(vocab_size::Int, d_model::Int, modes::Int, n_layers::Int, ctx_len::Int; d_ff::Int = 4 * d_model, rng::AbstractRNG) -> S4LanguageModel

Build the S4 language model. The embedding starts at `randn / sqrt(d_model)`, as in NanoGPT.

### Arguments
- `vocab_size::Int`: the number of characters.
- `d_model::Int`: the number of channels of every block.
- `modes::Int`: the number of complex modes of each channel.
- `n_layers::Int`: the number of blocks.
- `ctx_len::Int`: the context length that training and `generate(...)` use.
- `d_ff::Int`: the hidden width of each feedforward network.
- `rng::AbstractRNG`: the random number generator, for example `Xoshiro(42)`.

### Returns
An `S4LanguageModel`.
"""
function S4LanguageModel(vocab_size::Int, d_model::Int, modes::Int, n_layers::Int, ctx_len::Int;
    d_ff::Int = 4 * d_model, rng::AbstractRNG)::S4LanguageModel
    scale = 1.0f0 / sqrt(Float32(d_model)); # the scale of the starting embedding
    tok_emb = randn(rng, Float32, d_model, vocab_size) .* scale;
    blocks = S4Block[];
    for layer ∈ 1:n_layers # each block
        push!(blocks, S4Block(d_model, modes, d_ff; rng = rng));
    end
    lm_head = Dense(d_model => vocab_size; bias = false, init = Flux.glorot_uniform(rng));
    return S4LanguageModel(tok_emb, blocks, LayerNorm(d_model), lm_head, ctx_len);
end

"""
    (m::S4LanguageModel)(X_ids::AbstractMatrix{<:Integer}) -> Array{Float32,3}

The logits of the next character at every position of every sequence.

### Arguments
- `X_ids::AbstractMatrix{<:Integer}`: the input characters, size `(time, batch)`.

### Returns
The logits, size `(vocabulary, time, batch)`.
"""
function (m::S4LanguageModel)(X_ids::AbstractMatrix{<:Integer})
    (steps, batch) = size(X_ids); # the number of characters and sequences
    d_model = size(m.tok_emb, 1); # the number of channels
    H = reshape(m.tok_emb[:, vec(X_ids)], d_model, steps, batch); # the embedding of every character
    for block ∈ m.blocks # each block
        H = block(H); # reads the hidden states of the block before it
    end
    return m.lm_head(m.ln_final(H)); # the logits, (vocabulary, time, batch)
end

"""
    s4lm_loss(model::S4LanguageModel, X_ids::AbstractMatrix{<:Integer}, Y_ids::AbstractMatrix{<:Integer}) -> Float32

The mean cross-entropy of next-character prediction, the loss of NanoGPT. The targets `Y_ids` are
the inputs `X_ids` shifted by one character.

### Arguments
- `model::S4LanguageModel`: the model.
- `X_ids::AbstractMatrix{<:Integer}`: the input characters, size `(time, batch)`.
- `Y_ids::AbstractMatrix{<:Integer}`: the next characters, the same size.

### Returns
The loss, in natural-log units per character.
"""
function s4lm_loss(model::S4LanguageModel, X_ids::AbstractMatrix{<:Integer}, Y_ids::AbstractMatrix{<:Integer})
    logits = model(X_ids); # (vocabulary, time, batch)
    (vocabulary, steps, batch) = size(logits);
    return Flux.logitcrossentropy(reshape(logits, vocabulary, steps * batch), Flux.onehotbatch(vec(Y_ids), 1:vocabulary)); # one column per character of every sequence
end

"""
    n_parameters(model) -> Int

The number of trainable parameters of a model.

### Arguments
- `model`: an `S4LanguageModel` or a `NanoGPT`.

### Returns
The number of parameters that training changes.
"""
function n_parameters(model)::Int
    return sum(length, Flux.trainables(model));
end

"""
    draw_character(logits::AbstractVector{<:Real}, temperature::Float64, rng::AbstractRNG) -> Int

Choose the next character from its logits. With `temperature == 0` the function picks the most
likely character; otherwise it draws from the softmax of `logits / temperature`.

### Arguments
- `logits::AbstractVector{<:Real}`: the logits of the next character, one per character of the vocabulary.
- `temperature::Float64`: `0` for the most likely character, below `1` for safer draws, above `1` for bolder ones.
- `rng::AbstractRNG`: the random number generator of the draw.

### Returns
The id of the chosen character.
"""
function draw_character(logits::AbstractVector{<:Real}, temperature::Float64, rng::AbstractRNG)::Int

    # the most likely character -
    if temperature == 0.0
        return argmax(logits);
    end

    # draw from the softmax: walk the cumulative probabilities until they reach a uniform draw -
    probabilities = softmax(Float64.(logits) ./ temperature); # the softmax of logits / temperature
    u = rand(rng); # a uniform draw between 0 and 1
    total = 0.0; # the cumulative probability
    choice = length(probabilities); # the last character, if round-off leaves the total below u
    for k ∈ 1:length(probabilities) # each character of the vocabulary
        total = total + probabilities[k];
        if u <= total # the first character whose cumulative probability reaches u
            choice = k;
            break;
        end
    end

    # return -
    return choice;
end

"""
    generate(model, prompt_ids::Vector{Int}, n_new::Int; temperature::Float64 = 1.0, rng::AbstractRNG) -> Vector{Int}

Extend a prompt one character at a time. At each step the model reads the last `ctx_len`
characters again and gives the logits of the next one, and `draw_character(...)` chooses it.

### Arguments
- `model`: an `S4LanguageModel` or a `NanoGPT`.
- `prompt_ids::Vector{Int}`: the prompt, as character ids.
- `n_new::Int`: the number of characters to add.
- `temperature::Float64`: `0` for the most likely character, below `1` for safer draws, above `1` for bolder ones.
- `rng::AbstractRNG`: the random number generator of the draws.

### Returns
The prompt followed by the `n_new` new character ids.
"""
function generate(model, prompt_ids::Vector{Int}, n_new::Int;
    temperature::Float64 = 1.0, rng::AbstractRNG)::Vector{Int}
    ids = copy(prompt_ids);
    for step ∈ 1:n_new # each new character
        window = ids[max(1, length(ids) - model.ctx_len + 1):end]; # the last ctx_len characters
        logits = model(reshape(window, length(window), 1))[:, end, 1]; # the logits of the next character
        push!(ids, draw_character(logits, temperature, rng)); # append the new character
    end
    return ids;
end

"""
    step_model!(states, matrices, model::S4LanguageModel, id::Int) -> Vector{Float32}

Read one character with the recurrence of every layer. The function updates the hidden state of
each layer in place, `x_k = Ā x_{k-1} + B̄ u_k`, and returns the logits of the next character.

### Arguments
- `states::Vector{Matrix{ComplexF32}}`: the hidden state of each layer, each of size `(modes, d_model)`.
- `matrices`: the tuple `(Ā, B̄)` of each layer, from the `discretize(...)` function.
- `model::S4LanguageModel`: the model.
- `id::Int`: the character to read.

### Returns
The logits of the next character.
"""
function step_model!(states::Vector{Matrix{ComplexF32}}, matrices, model::S4LanguageModel, id::Int)::Vector{Float32}

    h = model.tok_emb[:, id]; # the embedding of the character
    for ℓ ∈ 1:length(model.blocks) # each block

        # initialize -
        block = model.blocks[ℓ];
        layer = block.memory; # the state space layer of the block
        x = states[ℓ]; # its hidden state, one column per channel
        (Ā, B̄) = matrices[ℓ]; # its discrete state and input matrices
        (modes, channels) = size(x);
        u = block.ln1(h); # the input of the state space layer
        y = zeros(Float32, channels); # the output of the state space layer

        # step the hidden state of every channel, and read its output -
        for c ∈ 1:channels
            output = 0.0f0; # Re(Σₙ C x_k)
            for n ∈ 1:modes
                x[n, c] = Ā[n, c] * x[n, c] + B̄[n, c] * u[c];
                output = output + real((layer.Cr[n, c] + im * layer.Ci[n, c]) * x[n, c]);
            end
            y[c] = output + layer.D[c] * u[c]; # plus the input that skips the state
        end

        # the rest of the block needs only the current character -
        h = h .+ block.mix(gelu.(y));
        h = h .+ block.ffn(block.ln2(h));
    end

    # return -
    return model.lm_head(model.ln_final(h));
end

"""
    generate_with_recurrence(model::S4LanguageModel, prompt_ids::Vector{Int}, n_new::Int; temperature::Float64 = 1.0, rng::AbstractRNG) -> Vector{Int}

Extend a prompt one character at a time with the recurrence of every layer. The model reads each
character once and keeps only the hidden states, so the work per character does not grow with the
length of the text. While the text has at most `ctx_len` characters, the logits equal those of
the `generate(...)` function, up to round-off.

### Arguments
- `model::S4LanguageModel`: the model.
- `prompt_ids::Vector{Int}`: the prompt, as character ids, with at least one character.
- `n_new::Int`: the number of characters to add.
- `temperature::Float64`: `0` for the most likely character, below `1` for safer draws, above `1` for bolder ones.
- `rng::AbstractRNG`: the random number generator of the draws.

### Returns
The prompt followed by the `n_new` new character ids.
"""
function generate_with_recurrence(model::S4LanguageModel, prompt_ids::Vector{Int}, n_new::Int;
    temperature::Float64 = 1.0, rng::AbstractRNG)::Vector{Int}

    # check -
    if isempty(prompt_ids) # the first logits need a character
        throw(ArgumentError("the prompt needs at least one character"));
    end

    # initialize: the discrete matrices of every layer, and a hidden state of zeros -
    matrices = [discretize(block.memory) for block ∈ model.blocks];
    states = [zeros(ComplexF32, size(block.memory.a)) for block ∈ model.blocks];

    # read the prompt -
    ids = copy(prompt_ids);
    logits = zeros(Float32, size(model.tok_emb, 2));
    for id ∈ prompt_ids # each character of the prompt
        logits = step_model!(states, matrices, model, id);
    end

    # draw each new character, and then read it -
    for step ∈ 1:n_new
        id = draw_character(logits, temperature, rng);
        push!(ids, id);
        logits = step_model!(states, matrices, model, id);
    end

    # return -
    return ids;
end

"""
    validation_loss(loss_function, model, validation_ids::Vector{Int}, ctx_len::Int) -> Float64

The mean loss of a model over the validation text, read in windows of `ctx_len + 1` characters
that start at characters `1`, `1 + ctx_len`, `1 + 2 ctx_len`, and so on. Neighboring windows share
one character, so each character after the first is a target once, up to the end of the last full
window. The same windows score the S4 model and NanoGPT.

### Arguments
- `loss_function`: the loss of the model, `s4lm_loss` or `nanogpt_loss`, called as `loss_function(model, X, Y)`.
- `model`: the model.
- `validation_ids::Vector{Int}`: the validation text, as character ids.
- `ctx_len::Int`: the number of input characters of each window.

### Returns
The mean cross-entropy per character, in natural-log units.
"""
function validation_loss(loss_function, model, validation_ids::Vector{Int}, ctx_len::Int)::Float64

    # the start of every window -
    starts = Int[];
    start = 1;
    while start + ctx_len <= length(validation_ids) # the window needs ctx_len + 1 characters
        push!(starts, start);
        start = start + ctx_len;
    end

    # the windows in batches of 64; every window has the same length, so batch means average evenly -
    total = 0.0;
    for first ∈ 1:64:length(starts) # each batch
        batch = starts[first:min(first + 63, length(starts))];
        X = zeros(Int, ctx_len, length(batch));
        Y = zeros(Int, ctx_len, length(batch));
        for (b, s) ∈ enumerate(batch) # each window
            X[:, b] = validation_ids[s:(s + ctx_len - 1)];
            Y[:, b] = validation_ids[(s + 1):(s + ctx_len)];
        end
        total = total + loss_function(model, X, Y) * length(batch);
    end

    # return -
    return total / length(starts);
end

"""
    loss_after_context(model, ids::Vector{Int}, targets::Vector{Int}, context_length::Int) -> Float64

The mean loss of a model on a set of target characters, when the model reads only the
`context_length` characters before each target. The same targets can score different context
lengths, which shows how far back the predictions of the model look.

### Arguments
- `model`: an `S4LanguageModel`, or a `NanoGPT` with `context_length` at most its `ctx_len`.
- `ids::Vector{Int}`: a text, as character ids.
- `targets::Vector{Int}`: the positions in `ids` of the characters to predict, each above `context_length`.
- `context_length::Int`: the number of characters that the model reads before each target.

### Returns
The mean cross-entropy of the target characters, in natural-log units.
"""
function loss_after_context(model, ids::Vector{Int}, targets::Vector{Int}, context_length::Int)::Float64

    # check -
    if minimum(targets) <= context_length # every target needs context_length characters before it
        throw(ArgumentError("every target must have at least context_length characters before it"));
    end

    # the targets in batches of 64 -
    total = 0.0;
    for first ∈ 1:64:length(targets) # each batch
        batch = targets[first:min(first + 63, length(targets))];
        X = zeros(Int, context_length, length(batch)); # the characters before each target
        for (b, target) ∈ enumerate(batch)
            X[:, b] = ids[(target - context_length):(target - 1)];
        end
        log_probabilities = logsoftmax(model(X)[:, end, :]; dims = 1); # of the character after the last one read
        for (b, target) ∈ enumerate(batch)
            total = total - log_probabilities[ids[target], b];
        end
    end

    # return -
    return total / length(targets);
end

end # module
