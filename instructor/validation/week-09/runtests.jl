# instructor/validation/week-09/runtests.jl
#
# Runs every week 9 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-09/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using Random
import JSON

const WEEK09 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-09"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables. The suite seeds the
# random number generator before each notebook that draws random numbers -
const L9A_LECTURE = run_notebook_timed(joinpath(WEEK09, "L9a", "CHEME-5820-L9a-Lecture-BagOfWordsAndCBOW-Spring-2027.ipynb"))
const L9A_BOW = run_notebook_timed(joinpath(WEEK09, "L9a", "CHEME-5820-L9a-Example-BagOfWords-Spring-2027.ipynb"))
Random.seed!(1234)
const L9A_CBOW = run_notebook_timed(joinpath(WEEK09, "L9a", "CHEME-5820-L9a-Example-CBOW-Spring-2027.ipynb"))
const L9A_SGD = run_notebook_timed(joinpath(WEEK09, "L9a", "CHEME-5820-L9a-Advanced-CBOWStochasticGradientDescent-Spring-2027.ipynb"))
const L9B_PATH = joinpath(WEEK09, "L9b", "CHEME-5820-L9b-Lab-CBOWAnalogies-Spring-2027.ipynb")
const L9B = run_notebook_timed(L9B_PATH; substitutions = CHECKIN)
const L9C_LECTURE_PATH = joinpath(WEEK09, "L9c", "CHEME-5820-L9c-Lecture-SkipGramAndGloVe-Spring-2027.ipynb")
const L9C_LECTURE = run_notebook_timed(L9C_LECTURE_PATH)
const L9C_SKIPGRAM = run_notebook_timed(joinpath(WEEK09, "L9c", "CHEME-5820-L9c-Example-SkipGram-Spring-2027.ipynb"))
const L9C_SKIPGRAM_GD = run_notebook_timed(joinpath(WEEK09, "L9c", "CHEME-5820-L9c-Advanced-SkipGramGradientDescent-Spring-2027.ipynb"))
const L9C_GLOVE = run_notebook_timed(joinpath(WEEK09, "L9c", "CHEME-5820-L9c-Example-GloVe-Spring-2027.ipynb"))
const L9C_ADAGRAD = run_notebook_timed(joinpath(WEEK09, "L9c", "CHEME-5820-L9c-Advanced-GloVeAdaGrad-Spring-2027.ipynb"))
const L9D_PATH = joinpath(WEEK09, "L9d", "CHEME-5820-L9d-Lab-SkipGram-Spring-2027.ipynb")
const L9D = run_notebook_timed(L9D_PATH; substitutions = CHECKIN)

# The words of the chemistry corpus, in lowercase, and its sentences, the nonempty lines -
# The saved L9b model answers the first analogy, acid : base :: oxidation : ?, with ph, and the lab states that
# the model returns none of the six expected words at rank 1 -
const L9B_FIRST_ANALOGY_ANSWER = "ph"

const CORPUS = readlines(joinpath(WEEK09, "L9b", "data", "chemistry-corpus.txt"))
const CORPUS_WORDS = [String(w) for line ∈ CORPUS for w ∈ split(lowercase(line))]
const CORPUS_SENTENCES = filter(!isempty, CORPUS)

@testset "L9a examples build the toy corpus embeddings" begin
    @test size(L9A_BOW.bow_matrix) == (6, length(L9A_BOW.vocabulary))
    @test L9A_BOW.cooccurrence_matrix == transpose(L9A_BOW.cooccurrence_matrix)
    @test L9A_CBOW.loss_history[end] < L9A_CBOW.loss_history[1]
end

@testset "L9c lecture has its three objectives, three takeaways, and the two new sections" begin
    cells = JSON.parsefile(L9C_LECTURE_PATH)["cells"]
    markdown = [join(c["source"]) for c ∈ cells if c["cell_type"] == "markdown"]
    objectives = only(filter(s -> occursin("__Learning Objectives:__", s), markdown))
    takeaways = only(filter(s -> occursin("__Key Takeaways", s), markdown))
    @test count(l -> startswith(l, "> * "), split(objectives, "\n")) == 3
    @test count(l -> startswith(l, "> * "), split(takeaways, "\n")) == 3
    headings = [lowercase(first(split(s, "\n"))) for s ∈ markdown]
    @test "## negative sampling as a contrastive objective" ∈ headings
    @test "## glove" ∈ headings
end

@testset "L9c examples train the skip-gram and GloVe embeddings" begin
    @test L9C_GLOVE.loss_history[end] < L9C_GLOVE.loss_history[1]
    @test L9C_SKIPGRAM.loss_history_softmax[end] < L9C_SKIPGRAM.loss_history_softmax[1]
    @test L9C_SKIPGRAM.loss_history_ns[end] < L9C_SKIPGRAM.loss_history_ns[1]
end

@testset "L9b saved CBOW model answers the first analogy" begin
    # the lab searches the curated words of its five categories; the first analogy is acid : base :: oxidation : ?
    curated = ["acid", "base", "proton", "ph", "salt", "buffer", "oxidation", "reduction", "electrons",
        "exothermic", "endothermic", "heat", "enthalpy", "energy", "releases", "absorbs", "solid", "liquid",
        "gas", "melting", "boiling", "freezing", "condensation", "catalyst", "reaction", "rate", "activation", "enzymes"]
    sub_vocabulary = Dict(w => L9B.vocabulary[w] for w ∈ curated if haskey(L9B.vocabulary, w))
    answer = L9B.solve_analogy(L9B.W1, sub_vocabulary, "acid", "base", "oxidation"; top_k = 3)
    @test answer[1][1] == L9B_FIRST_ANALOGY_ANSWER
    analogies = [("acid", "base", "oxidation", "reduction"), ("oxidation", "reduction", "acid", "base"),
        ("exothermic", "releases", "endothermic", "absorbs"), ("melting", "solid", "boiling", "liquid"),
        ("freezing", "liquid", "condensation", "gas"), ("acid", "proton", "reduction", "electrons")]
    number_correct = 0
    for (a, b, c, expected) ∈ analogies
        if L9B.solve_analogy(L9B.W1, sub_vocabulary, a, b, c; top_k = 3)[1][1] == expected
            number_correct += 1
        end
    end
    @test number_correct == 0
    @test size(L9B.W1, 2) == length(L9B.vocabulary)
end

@testset "L9d saved skip-gram models match the corpus vocabulary" begin
    @test length(L9D.sentences) == length(CORPUS_SENTENCES)
    for W ∈ (L9D.W1_sg, L9D.W1_ns, L9D.W1_cbow)
        @test size(W, 2) == length(L9D.vocabulary)
    end
    @test length(L9D.skipgram_pairs) > length(L9D.cbow_pairs)
    # the saved models were trained at the lab's learning rate, and each loss falls from its first to its last epoch -
    @test L9D.eta == 0.0025
    for history ∈ (L9D.loss_sg, L9D.loss_ns, L9D.loss_cbow)
        @test history[end] < history[1]
        @test count(diff(history) .> 1e-3) == 0
    end
    @test length(L9D.loss_sg) == 30 && length(L9D.loss_ns) == 100 && length(L9D.loss_cbow) == 100
    # both skip-gram models put base nearest to acid, and the lab's check reads the shared count -
    @test L9D.neighbor_table.full_softmax[1] == "base"
    @test L9D.neighbor_table.negative_sampling[1] == "base"
    @test L9D.number_of_shared_neighbors == 2
end

"""
    most_common_share(checkin_number::Function) -> Float64

The share of the session codes `1000` to `9999` that give the most common check-in number. A student
who types that number without running the lab matches this share of the sessions.
"""
function most_common_share(checkin_number::Function)::Float64
    counts = Dict{Float64, Int}()
    for code ∈ 1000:9999
        number = checkin_number(code)
        counts[number] = get(counts, number, 0) + 1
    end
    return maximum(values(counts)) / 9000
end

@testset "L9b check-in number" begin
    vocabulary = sort(unique(CORPUS_WORDS))
    picked = vocabulary[checkin_case(4821, length(vocabulary))]
    @test L9B.checkin_number(4821) == findfirst(==(picked), CORPUS_WORDS)
    @test most_common_share(L9B.checkin_number) < 0.03 # the number is hard to guess
    @test_throws ArgumentError L9B.checkin_number(0)
end

@testset "L9d check-in number" begin
    k = checkin_case(4821, length(CORPUS_SENTENCES))
    @test L9D.checkin_number(4821) == sum(length(split(s)) for s ∈ CORPUS_SENTENCES[1:k])
    @test most_common_share(L9D.checkin_number) < 0.03 # the number is hard to guess
    @test_throws ArgumentError L9D.checkin_number(0)
end

@testset "week 9 lab structure" begin
    for path ∈ (L9B_PATH, L9D_PATH)
        s = lab_structure(path)
        @test s.activities == 3
        @test s.last_code_cell == CHECKIN_CELL
        @test s.outputs == 0
    end
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK09))
end
