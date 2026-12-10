# instructor/validation/week-13/runtests.jl
#
# Runs every week 13 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-13/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for checkin_case
using Test
using JLD2, Random
import JSON

const WEEK13 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-13"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# The full GloVe file that instructor/data/make_week13_glove.jl reads. It is on the build computer only -
const FULL_GLOVE = normpath(joinpath(@__DIR__, "..", "..", "..", "..", "CHEME-5820-Instances", "Spring-2026",
    "CHEME-5820-Labs-Spring-2026", "labs", "week-10", "L10b", "data", "glove.6B.100d.txt"))

# The sentiment example saves the classifier it trains to this file, and loads the file on a later run. The
# suite removes the file before the run, so that the example trains, and after the run, so that the file is
# never committed -
const SENTIMENT_CHECKPOINT = joinpath(WEEK13, "L13a", "data", "attention_sentiment_H64.jld2")
rm(SENTIMENT_CHECKPOINT; force = true)

# Run every notebook at the top level, before the test sets read its variables -
const L13A_LECTURE_PATH = joinpath(WEEK13, "L13a", "CHEME-5820-L13a-Lecture-Transformers-Spring-2027.ipynb")
const L13A_LECTURE = run_notebook_timed(L13A_LECTURE_PATH)
const L13A_SENTIMENT = run_notebook_timed(joinpath(WEEK13, "L13a", "CHEME-5820-L13a-Example-AttentionSentiment-Spring-2027.ipynb"))
rm(SENTIMENT_CHECKPOINT; force = true)
const L13A_DERIVATION = run_notebook_timed(joinpath(WEEK13, "L13a", "CHEME-5820-L13a-Derivation-Attention-Spring-2027.ipynb"))
const L13A_NANOGPT = run_notebook_timed(joinpath(WEEK13, "L13a", "CHEME-5820-L13a-Example-NanoGPTShakespeare-Spring-2027.ipynb"))
const L13B_PATH = joinpath(WEEK13, "L13b", "CHEME-5820-L13b-Lab-NanoGPT-Spring-2027.ipynb")
const L13B = run_notebook_timed(L13B_PATH; substitutions = CHECKIN)

@testset "L13a lecture has its three objectives, three takeaways, and the four sections in order" begin
    cells = JSON.parsefile(L13A_LECTURE_PATH)["cells"]
    markdown = [join(c["source"]) for c ∈ cells if c["cell_type"] == "markdown"]
    objectives = only(filter(s -> occursin("__Learning Objectives:__", s), markdown))
    takeaways = only(filter(s -> occursin("__Key Takeaways", s), markdown))
    @test count(l -> startswith(l, "> * "), split(objectives, "\n")) == 3
    @test count(l -> startswith(l, "> * "), split(takeaways, "\n")) == 3
    headings = [lowercase(first(split(s, "\n"))) for s ∈ markdown]
    sections = ["## attention as retrieval", "## self-attention", "## the transformer block", "## the gpt-style decoder"]
    positions = Int[]
    for section ∈ sections
        position = findfirst(==(section), headings)
        @test position !== nothing
        if position !== nothing
            push!(positions, position)
        end
    end
    @test issorted(positions)
end

@testset "the GloVe subset holds the full vector of every review word" begin
    subset = L13A_SENTIMENT.glove
    words = Set{String}()
    for review ∈ L13A_SENTIMENT.reviews_df.review
        for word ∈ L13A_SENTIMENT._tokenize(String(review))
            push!(words, word)
        end
    end
    @test issubset(Set(keys(subset)), words) # the subset keeps no word that the reviews do not use
    if isfile(FULL_GLOVE)
        matched = 0
        for line ∈ eachline(FULL_GLOVE)
            word = first(split(line, ' '; limit = 2))
            if word ∈ words
                matched += 1
                @test haskey(subset, word) && subset[word] == Float32.(parse.(Float64, split(line)[2:end]))
            end
        end
        @test matched == length(subset)
    else
        @info "The full GloVe file is not on this computer, so the subset is not compared with it" FULL_GLOVE
        @test_skip isfile(FULL_GLOVE)
    end
end

@testset "L13a sentiment example classifies better than chance" begin
    @test L13A_SENTIMENT.test_acc > 1 / 3
end

@testset "L13b lab loads the saved NanoGPT and generates text" begin
    path = joinpath(WEEK13, "L13b", "data", "nanogpt_d64_h8_l4_c128.jld2")
    state = JLD2.load(path, "model_state")
    @test L13B.model.tok_emb == state.tok_emb
    @test L13B.model.lm_head.weight == state.lm_head.weight
    @test L13B.val_history == JLD2.load(path, "val_history")
    prompt = "ROMEO:"
    text = L13B.sample_text(L13B.model, L13B.vocab, prompt, 200; temperature = 0.8, rng = MersenneTwister(1))
    @test length(text) == length(prompt) + 200
    @test startswith(text, prompt)
end

@testset "the NanoGPT example loads its saved model, and the lecture's parameter counts match both models" begin
    path = joinpath(WEEK13, "L13a", "data", "nanogpt_d64_h4_l2_c128.jld2")
    state = JLD2.load(path, "model_state")
    @test L13A_NANOGPT.model.tok_emb == state.tok_emb
    @test L13A_NANOGPT.val_history == JLD2.load(path, "val_history")
    @test L13A_NANOGPT.n_parameters(L13A_NANOGPT.model) == 116_096
    @test L13B.n_parameters(L13B.model) == 215_552
    lecture = join([join(c["source"]) for c ∈ JSON.parsefile(L13A_LECTURE_PATH)["cells"]])
    @test occursin("116{,}096", lecture) && occursin("215{,}552", lecture)
end

@testset "L13b heatmap shows the attention of block ATTN_BLOCK_INDEX on that block's real input" begin
    model = L13B.model
    ids = L13B.encode(L13B.input_chars, L13B.vocab)
    T = length(ids)
    H = reshape(model.tok_emb[:, ids] .+ model.pos_emb[:, 1:T], size(model.tok_emb, 1), T, 1)
    for b ∈ 1:(L13B.ATTN_BLOCK_INDEX - 1)
        H = model.blocks[b](H)
    end
    block = model.blocks[L13B.ATTN_BLOCK_INDEX]
    expected = L13B.causal_attention_weights(block.attn, block.ln1(H))
    @test L13B.ATTN_BLOCK_INDEX > 1 # the 2026 lab skipped blocks 1 to ATTN_BLOCK_INDEX - 1
    @test L13B.attn_w ≈ expected
    A = L13B.attn_w[:, :, L13B.ATTN_HEAD_INDEX, 1]
    @test all(A[i, j] == 0 for i ∈ 1:T, j ∈ 1:T if j > i) # the causal mask
end

@testset "L13b check-in number" begin
    lines = filter(!isempty, readlines(joinpath(WEEK13, "L13b", "data", "input.txt")))
    line = lines[checkin_case(4821, length(lines))]
    expected = 0
    for c ∈ line
        expected += Int(c)
    end
    @test L13B.checkin_number(4821) == expected
    @test_throws ArgumentError L13B.checkin_number(0)
end

@testset "week 13 lab structure" begin
    s = lab_structure(L13B_PATH)
    @test s.activities == 3
    @test s.last_code_cell == CHECKIN_CELL
    @test s.outputs == 0
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK13))
end
