# The functions that the L1a demo uses to make the transformer write. The transformer itself is in
# NanoGPT.jl, and the function that picks the next character, sample_next_token(...), is in Sample.jl.

"""
    load_writer(path) -> Tuple{NanoGPT, NanoGPT, CharVocabulary}

Build two copies of the same small transformer, and load the trained parameters into the second copy.

### Arguments
- `path`: the file that holds the trained parameters and the characters that the transformer can write.

### Returns
- `untrained::NanoGPT`: the transformer with random parameters.
- `trained::NanoGPT`: the transformer with the trained parameters.
- `vocabulary::CharVocabulary`: the characters that the transformer can read and write.
"""
function load_writer(path)
    file = load(path);
    vocabulary = build_vocab(file["characters"]);
    untrained = NanoGPT(vocabulary.vocab_size, 64, 8, 4, 128; d_ff = 256);
    trained = NanoGPT(vocabulary.vocab_size, 64, 8, 4, 128; d_ff = 256);
    Flux.loadmodel!(trained, file["model_state"]);
    return untrained, trained, vocabulary;
end

"""
    keep_known(text, vocabulary) -> String

Remove the characters that the transformer does not know, for example `5` or `(`, and print them.

### Arguments
- `text`: the text that the class typed.
- `vocabulary`: the characters that the transformer knows.

### Returns
- `String`: the text without the unknown characters.
"""
function keep_known(text, vocabulary)::String
    known = "";
    unknown = "";
    for character ∈ text
        if haskey(vocabulary.char_to_id, character)
            known = known * character;
        else
            unknown = unknown * character;
        end
    end
    if (isempty(unknown) == false)
        println("(the transformer does not know these characters: ", unknown, ")");
    end
    return known;
end

"""
    write_text(model, vocabulary, opening; number_of_characters = 400, temperature = 0.6, pause = 0.01) -> String

Continue the text `opening` one character at a time, and print each character when the model picks it.

### Arguments
- `model`: the transformer.
- `vocabulary`: the characters that the transformer knows.
- `opening`: the text to continue.
- `number_of_characters`: how many characters to write.
- `temperature`: how daring the choices are. Near 0, the model always picks the most likely character.
- `pause`: the time to wait after each character, in seconds.

### Returns
- `String`: the opening and its continuation.
"""
function write_text(model, vocabulary, opening; number_of_characters = 400, temperature = 0.6, pause = 0.01)::String

    # initialize -
    opening = keep_known(opening, vocabulary);
    tokens = encode(opening, vocabulary); # each character becomes a whole number
    print(opening);

    # main loop: one character per pass -
    for k ∈ 1:number_of_characters
        first_token = max(1, length(tokens) - model.ctx_len + 1); # the model reads at most ctx_len characters
        window = tokens[first_token:end];
        scores = model(reshape(window, length(window), 1));
        next_token = sample_next_token(scores[:, end, 1]; temperature = temperature, top_k = 10);
        push!(tokens, next_token);
        print(vocabulary.id_to_char[next_token]);
        flush(stdout); # show the character now
        sleep(pause);
    end
    println();

    # return -
    return decode(tokens, vocabulary);
end

"""
    look_inside(model, vocabulary, text, layer) -> NamedTuple

Run the transformer on `text` up to one attention layer, and collect what that layer receives and what it
returns for the last character.

### Arguments
- `model`: the transformer.
- `vocabulary`: the characters that the transformer knows.
- `text`: the text to read, at most `model.ctx_len` characters.
- `layer`: which of the four attention layers to look at.

### Returns
- `attention`: the attention layer.
- `Z::Matrix{Float32}`: what the layer receives, one column per character.
- `output::Vector{Float32}`: what the layer returns for the last character.
"""
function look_inside(model, vocabulary, text, layer)

    # turn each character into a vector: what the character is, plus where it stands in the text -
    tokens = encode(text, vocabulary);
    number_of_characters = length(tokens);
    H = model.tok_emb[:, tokens] .+ model.pos_emb[:, 1:number_of_characters];
    H = reshape(H, size(H, 1), number_of_characters, 1); # the model expects a third dimension, one text per slice

    # run the layers below the one we look at -
    for k ∈ 1:(layer - 1)
        H = model.blocks[k](H);
    end

    # run the attention layer -
    block = model.blocks[layer];
    Z = block.ln1(H);
    output = block.attn(Z);
    return (attention = block.attn, Z = Z[:, :, 1], output = output[:, end, 1]);
end

"""
    attend_by_hand(attention, Z) -> Vector{Float32}

Compute the output of an attention layer for the last character with `attend(...)`. The layer has eight
heads. Each head makes its own vectors from the columns of `Z`, and calls the same one line.

### Arguments
- `attention::CausalAttention`: the attention layer.
- `Z::Matrix{Float32}`: what the layer receives, one column per character.

### Returns
- `Vector{Float32}`: the output of the layer for the last character.
"""
function attend_by_hand(attention, Z)::Vector{Float32}

    # each head compares with the columns of X, averages the columns of Y, and asks about s -
    X = attention.WK' * Z;
    Y = attention.WV' * Z;
    s = attention.WQ' * Z[:, end];
    β = 1 / sqrt(Float32(attention.d_head));

    # main loop: one head per pass -
    averages = zeros(Float32, length(s));
    for head ∈ 1:attention.n_heads
        rows = ((head - 1) * attention.d_head + 1):(head * attention.d_head); # the rows that belong to this head
        averages[rows] = attend(X[rows, :], Y[rows, :], s[rows], β);
    end

    # the layer mixes the answers of its heads with one more matrix -
    return attention.WO' * averages;
end

"""
    weights_by_hand(attention, Z, head) -> Vector{Float32}

Compute the softmax weights of one head: how much the head counts each character of the text when the
transformer is about to write the next character.

### Arguments
- `attention::CausalAttention`: the attention layer.
- `Z::Matrix{Float32}`: what the layer receives, one column per character.
- `head`: which of the eight heads to look at.

### Returns
- `Vector{Float32}`: one weight per character. The weights add up to one.
"""
function weights_by_hand(attention, Z, head)::Vector{Float32}
    rows = ((head - 1) * attention.d_head + 1):(head * attention.d_head);
    X = (attention.WK' * Z)[rows, :];
    s = (attention.WQ' * Z[:, end])[rows];
    β = 1 / sqrt(Float32(attention.d_head));
    return softmax(β * (X' * s));
end

"""
    show_weights(text, weights) -> Plots.Plot

Draw one bar per character of a text. The height of each bar is the weight of that character. The symbol ¶
marks a line break.

### Arguments
- `text`: the text that the transformer read.
- `weights`: one weight per character, from `weights_by_hand(...)`.

### Returns
- `Plots.Plot`: the bar chart, which the notebook displays.
"""
function show_weights(text, weights)

    # make one label per character -
    labels = String[];
    for character ∈ text
        if (character == '\n')
            push!(labels, "¶");
        else
            push!(labels, string(character));
        end
    end

    # draw the bars -
    number_of_characters = length(labels);
    return bar(1:number_of_characters, weights; xticks = (1:number_of_characters, labels), xrotation = 0,
        legend = false, linewidth = 0, color = 1, grid = false, size = (900, 300), tickfontsize = 10,
        xlims = (0, number_of_characters + 1), ylims = (0, 1), ylabel = "weight", bottom_margin = 5Plots.mm,
        left_margin = 5Plots.mm);
end
