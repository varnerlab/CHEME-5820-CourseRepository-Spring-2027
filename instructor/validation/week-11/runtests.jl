# instructor/validation/week-11/runtests.jl
#
# Runs every week 11 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-11/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using CSV, DataFrames, FileIO, Flux, Images, Random, Statistics

const WEEK11 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-11"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables. Each notebook seeds
# its own random draws in its Include.jl file -
const L11A_LECTURE = run_notebook_timed(joinpath(WEEK11, "L11a", "CHEME-5820-L11a-Lecture-SpikingNeuralNetworks-Spring-2027.ipynb"))
const L11A_EXAMPLE = run_notebook_timed(joinpath(WEEK11, "L11a", "CHEME-5820-L11a-Example-SpikingNeuralNetwork-Spring-2027.ipynb"))
const L11B_PATH = joinpath(WEEK11, "L11b", "CHEME-5820-L11b-Lab-SpikingHebbianMemory-Spring-2027.ipynb")
const L11B = run_notebook_timed(L11B_PATH; substitutions = CHECKIN)
const L11C_LECTURE = run_notebook_timed(joinpath(WEEK11, "L11c", "CHEME-5820-L11c-Lecture-Autoencoders-Spring-2027.ipynb"))
const L11C_EXAMPLE = run_notebook_timed(joinpath(WEEK11, "L11c", "CHEME-5820-L11c-Example-AutoencoderDigits-Spring-2027.ipynb"))
const L11C_ADAM = run_notebook_timed(joinpath(WEEK11, "L11c", "CHEME-5820-L11c-Advanced-Adam-Spring-2027.ipynb"))
const L11D_PATH = joinpath(WEEK11, "L11d", "CHEME-5820-L11d-Lab-FaceAutoencoder-Spring-2027.ipynb")
const L11D = run_notebook_timed(L11D_PATH; substitutions = CHECKIN)

@testset "L11b lab recalls each stored digit" begin
    @test length(L11B.recall_imgs) == length(L11B.DIGITS_TO_STORE)

    # each recalled digit correlates most with its own original, and strongly -
    N = length(L11B.recall_imgs)
    for i ∈ 1:N
        own = cor(vec(L11B.recall_imgs[i]), vec(L11B.imgs_t3[i]))
        @test own > 0.8
        for j ∈ 1:N
            if j != i
                @test own > cor(vec(L11B.recall_imgs[i]), vec(L11B.imgs_t3[j]))
            end
        end
    end

    # recall gets worse as the memory stores more images, and fails past a few images -
    sweep = L11B.capacity_table
    @test sweep.number_of_stored_images[1] == 1
    @test sweep.mean_recall_correlation[1] > 0.9
    @test sweep.mean_recall_correlation[end] < 0.9
    @test sweep.mean_recall_correlation[end] < sweep.mean_recall_correlation[1]
end

@testset "L11b check-in number" begin
    # the 300 digit images, in the order the lab lists them: the digits 0 to 9, each sorted by file name -
    files = String[]
    for digit ∈ 0:9
        folder = joinpath(WEEK11, "L11b", "data", "mnist", string(digit))
        for name ∈ sort(filter(f -> endswith(f, ".jpg"), readdir(folder)))
            push!(files, joinpath(folder, name))
        end
    end
    @test length(files) == 300
    image = Float64.(Gray.(load(files[checkin_case(4821, 300)])))
    @test L11B.checkin_number(4821) == round(mean(image), digits = 4)
    @test_throws ArgumentError L11B.checkin_number(0)
end

@testset "L11c example trains the digit autoencoder" begin
    @test L11C_EXAMPLE.loss_history[end] < L11C_EXAMPLE.loss_history[1]
    @test size(L11C_EXAMPLE.Z) == (2, size(L11C_EXAMPLE.X_train, 2))
end

@testset "L11d autoencoder reconstructs the faces better than the mean face" begin
    X = L11D.X
    @test size(X) == (4096, 400)
    autoencoder_error = mean((L11D.autoencoder(X) .- X) .^ 2)
    mean_face_error = mean((X .- mean(X, dims = 2)) .^ 2)
    @test autoencoder_error < mean_face_error
    @test L11D.reconstruction_error ≈ round(autoencoder_error, sigdigits = 3)
end

@testset "L11d check-in number" begin
    faces = CSV.read(joinpath(WEEK11, "L11d", "data", "olivetti_faces.csv"), DataFrame; header = false)
    @test size(faces) == (400, 4096)
    expected = round(mean(Vector{Float64}(faces[checkin_case(4821, 400), :])), digits = 4)
    @test L11D.checkin_number(4821) == expected
    @test_throws ArgumentError L11D.checkin_number(0)
end

@testset "week 11 lab structure" begin
    for path ∈ (L11B_PATH, L11D_PATH)
        s = lab_structure(path)
        @test s.activities == 3
        @test s.last_code_cell == CHECKIN_CELL
        @test s.outputs == 0
    end
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK11))
end
