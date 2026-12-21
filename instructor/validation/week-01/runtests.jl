# instructor/validation/week-01/runtests.jl
#
# Runs every week 1 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-01/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # checkin_case and the datasets, for the expected values
using Test, JLD2, LinearAlgebra, Random, Statistics

const WEEK01 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-01"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# A fresh download has no output folders, because git and the bundle builder drop empty folders.
# Delete them here, so that the test shows that each Include.jl creates its own -
for folder in (joinpath(WEEK01, "L1a", "tmp"), joinpath(WEEK01, "L1c", "tmp"), joinpath(WEEK01, "L1c", "frames"), joinpath(WEEK01, "L1d", "tmp"))
    rm(folder; force = true, recursive = true)
end

# Run every notebook at the top level, before the test sets read its variables. The L1a demo draws from
# random static, so the suite seeds the random number generator first -
const L1A_LECTURE = run_notebook(joinpath(WEEK01, "L1a", "CHEME-5820-L1a-Lecture-CourseIntroduction-Spring-2027.ipynb"))
Random.seed!(5820)
const L1A_DEMO = run_notebook_timed(joinpath(WEEK01, "L1a", "CHEME-5820-L1a-Example-OneEquation-Spring-2027.ipynb"))
const L1B = run_notebook(joinpath(WEEK01, "L1b", "CHEME-5820-L1b-Lab-SetupAndSystemCheck-Spring-2027.ipynb");
    substitutions = vcat(["my_netid = nothing" => "my_netid = \"abc123\""], CHECKIN))
const L1C_NOTEBOOKS = [
    "CHEME-5820-L1c-Lecture-KMeans-Spring-2027.ipynb",
    "CHEME-5820-L1c-Example-KMeansCustomerSpending-Spring-2027.ipynb",
    "CHEME-5820-L1c-Advanced-CHIScore-Spring-2027.ipynb",
    "CHEME-5820-L1c-Advanced-SilhouetteScore-Spring-2027.ipynb",
]
const L1C = [run_notebook(joinpath(WEEK01, "L1c", name)) for name in L1C_NOTEBOOKS]
const L1D_STUDENT = run_notebook(joinpath(WEEK01, "L1d", "CHEME-5820-L1d-Lab-KMeansHeartFailure-Spring-2027.ipynb");
    substitutions = CHECKIN)
const L1D_SOLUTION = run_notebook(joinpath(WEEK01, "L1d", "CHEME-5820-L1d-Lab-KMeansHeartFailureSolution-Spring-2027.ipynb");
    substitutions = CHECKIN)
const L1D_ALGORITHM = run_notebook(joinpath(WEEK01, "L1d", "CHEME-5820-L1d-Algorithm-KMeans-Spring-2027.ipynb"))

# The check-in numbers, computed at the top level for the same reason -
const L1B_NUMBER = L1B.checkin_number(4821)
const L1D_NUMBER = L1D_STUDENT.checkin_number(4821)
const L1B_GREETING = L1B.greetings("abc123")
const L1B_EMPTY_NETID = try
    L1B.greetings(nothing)
    ""
catch error
    sprint(showerror, error)
end

# The L1a demo is run live, so its functions are tested at the settings that the class can choose. Each
# result is computed at the top level, before the test sets read it -
const L1A_X = L1A_DEMO.X
const L1A_COVERED = [L1A_DEMO.remember(L1A_X, L1A_DEMO.cover(L1A_X[:, k], 0.5), 200) for k in 1:size(L1A_X, 2)]
Random.seed!(5820)
const L1A_NOISY = [L1A_DEMO.remember(L1A_X, L1A_DEMO.add_static(L1A_X[:, k], 0.08), 200) for k in 1:size(L1A_X, 2)]
const L1A_BLURRY = L1A_DEMO.draw_number(L1A_DEMO.digits, "0123456789", 5)
const L1A_COPIES = L1A_DEMO.draw_number(L1A_DEMO.digits, "01/23/4567 89", 40) # skips the slashes and the space
const L1A_OPENINGS = ["CORNELL:\nTo study, or not to study", "ROMEO:\n", "A", repeat("To be, or not to be, ", 10)]
const L1A_UNKNOWN = redirect_stdout(devnull) do
    L1A_DEMO.keep_known("CHEME 5820: (go!)", L1A_DEMO.vocabulary)
end
const L1A_LAYER_ERRORS = Float64[]
for opening in L1A_OPENINGS, layer in 1:4
    text = String(last(opening, 128))
    inside = L1A_DEMO.look_inside(L1A_DEMO.trained, L1A_DEMO.vocabulary, text, layer)
    push!(L1A_LAYER_ERRORS, maximum(abs.(L1A_DEMO.attend_by_hand(inside.attention, inside.Z) .- inside.output)))
end
const L1A_HEAD = let
    inside = L1A_DEMO.look_inside(L1A_DEMO.trained, L1A_DEMO.vocabulary, L1A_OPENINGS[1], 3)
    L1A_DEMO.weights_by_hand(inside.attention, inside.Z, 3)
end

@testset "L1a demo remembers" begin
    columns = 1:size(L1A_X, 2)
    @test size(L1A_X) == (784, 1000)
    matches = [argmax(L1A_X' * L1A_COVERED[k]) for k in columns]
    @test count(matches .== columns) == 990 # the count that the notebook states
    @test L1A_DEMO.labels[matches] == L1A_DEMO.labels # every miss is another image of the same digit
    @test count(k -> argmax(L1A_X' * L1A_NOISY[k]) == k, columns) > 980
    @test sum(abs2, L1A_DEMO.attend(L1A_X, L1A_X[:, 1], 0) .- mean(L1A_X, dims = 2)) < 1e-8 # β = 0 is the plain average
end

@testset "L1a demo draws" begin
    @test length(L1A_DEMO.drawings.steps) == 4 # one drawing per digit of 5820
    @test filesize(joinpath(WEEK01, "L1a", "tmp", "drawing.gif")) > 100_000
    similarity(drawing, stored) = drawing' * stored / norm(drawing)
    @test length(L1A_COPIES.finished) == 10
    @test all(similarity.(L1A_COPIES.finished, L1A_COPIES.copies) .> 0.97) # at β = 40, each drawing copies one image
    @test all(similarity.(L1A_BLURRY.finished, L1A_BLURRY.copies) .< 0.96) # at β = 5, each drawing is an average
end

@testset "L1a demo writes" begin
    @test L1A_DEMO.n_parameters(L1A_DEMO.trained) == 215_552
    @test L1A_UNKNOWN == "CHEME : go!" # the unknown characters are dropped, not an error
    @test maximum(L1A_LAYER_ERRORS) < 1e-3 # the one line gives the output of every attention layer
    @test sum(L1A_HEAD) ≈ 1
    @test L1A_OPENINGS[1][argmax(L1A_HEAD)] == '\n'
    @test maximum(L1A_HEAD) > 0.9 # the notebook says "almost all of its weight"
end

@testset "L1a copies match their sources" begin
    week13 = joinpath(WEEK01, "..", "week-13", "L13b")
    for name in ("Shakespeare.jl", "CausalAttention.jl", "DecoderBlock.jl", "NanoGPT.jl", "Sample.jl")
        @test read(joinpath(WEEK01, "L1a", "src", name)) == read(joinpath(week13, "src", name))
    end
    file = load(joinpath(WEEK01, "L1a", "data", "nanogpt-shakespeare.jld2"))
    @test file["characters"] == String(sort(unique(collect(read(joinpath(week13, "data", "input.txt"), String)))))
    digits300 = load(joinpath(WEEK01, "L1a", "data", "mnist-digits-300.jld2"))
    digits1000 = load(joinpath(WEEK01, "..", "week-03", "data", "mnist-digits-1000.jld2"))
    @test digits300["images"][:, :, 1:300] == digits1000["images"][:, :, findall(digits1000["labels"] .== 0)[1:300]]
    @test [count(==(digit), digits300["labels"]) for digit in 0:9] == fill(300, 10)
end

@testset "L1b setup lab" begin
    @test L1B.my_netid == "abc123"
    @test L1B_GREETING == "Hello, abc123!"
    @test occursin("NetID", L1B_EMPTY_NETID) # a student who skips the edit gets a message, not a MethodError
    @test size(L1B.X) == (10_000, 2)
    @test L1B_NUMBER == round(mean(randn(Xoshiro(4821), 10_000)); digits = 3)
end

@testset "L1c K-means example" begin
    example = L1C[2]
    @test isfile(joinpath(WEEK01, "L1c", "tmp", "data-1.jld2")) # verbose clustering wrote its iterations
    @test isdir(joinpath(WEEK01, "L1c", "frames"))
    @test length(example.result.assignments) == 200
    @test sort(unique(example.result.assignments)) == collect(1:example.K)
    @test size(example.performance_array_silhouette) == (9, 2)
end

@testset "L1d K-means lab" begin
    for workspace in (L1D_STUDENT, L1D_SOLUTION)
        @test length(workspace.result.assignments) == 299
        @test size(workspace.D) == (299, 12) # the death_event label is left out of the clustering
        @test isfile(joinpath(WEEK01, "L1d", "tmp", "data-1.jld2"))
    end
    @test L1D_STUDENT.result.assignments == L1D_SOLUTION.result.assignments # both notebooks seed the same start
    expected = round(MyHeartDiseaseClinicalDataset()[checkin_case(4821, 299), :serum_creatinine]; digits = 3)
    @test L1D_NUMBER == expected
end

@testset "week 1 names this course and term" begin
    files = String[joinpath(WEEK01, "README.md")]
    for (root, _, names) in walkdir(WEEK01)
        for name in names
            if endswith(name, ".ipynb") || name == "Include.jl"
                push!(files, joinpath(root, name))
            end
        end
    end
    @test length(files) >= 14
    for path in files
        text = read(path, String)
        @test !occursin("Spring 2026", text)
        @test !occursin("Spring-2026", text)
        @test !occursin("pwd()", text)
    end
end
