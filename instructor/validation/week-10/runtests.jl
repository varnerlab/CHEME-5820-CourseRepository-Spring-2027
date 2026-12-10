# instructor/validation/week-10/runtests.jl
#
# Runs every week 10 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-10/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using CSV, DataFrames, FileIO, Flux, Images, Random, Statistics

const WEEK10 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-10"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables. Each notebook seeds
# its own random draws in its Include.jl file -
const L10A_LECTURE = run_notebook_timed(joinpath(WEEK10, "L10a", "CHEME-5820-L10a-Lecture-SpikingNeuralNetworks-Spring-2027.ipynb"))
const L10A_EXAMPLE = run_notebook_timed(joinpath(WEEK10, "L10a", "CHEME-5820-L10a-Example-SpikingNeuralNetwork-Spring-2027.ipynb"))
const L10B_PATH = joinpath(WEEK10, "L10b", "CHEME-5820-L10b-Lab-SpikingHebbianMemory-Spring-2027.ipynb")
const L10B = run_notebook_timed(L10B_PATH; substitutions = CHECKIN)
const L10C_LECTURE = run_notebook_timed(joinpath(WEEK10, "L10c", "CHEME-5820-L10c-Lecture-Autoencoders-Spring-2027.ipynb"))
const L10C_EXAMPLE = run_notebook_timed(joinpath(WEEK10, "L10c", "CHEME-5820-L10c-Example-AutoencoderDigits-Spring-2027.ipynb"))
const L10C_ADAM = run_notebook_timed(joinpath(WEEK10, "L10c", "CHEME-5820-L10c-Advanced-Adam-Spring-2027.ipynb"))
const L10D_PATH = joinpath(WEEK10, "L10d", "CHEME-5820-L10d-Lab-FaceAutoencoder-Spring-2027.ipynb")
const L10D = run_notebook_timed(L10D_PATH; substitutions = CHECKIN)

@testset "L10b lab recalls each stored digit" begin
    @test length(L10B.recall_imgs) == length(L10B.DIGITS_TO_STORE)

    # each recalled digit correlates most with its own original, and strongly -
    N = length(L10B.recall_imgs)
    for i ∈ 1:N
        own = cor(vec(L10B.recall_imgs[i]), vec(L10B.imgs_t3[i]))
        @test own > 0.8
        for j ∈ 1:N
            if j != i
                @test own > cor(vec(L10B.recall_imgs[i]), vec(L10B.imgs_t3[j]))
            end
        end
    end

    # recall gets worse as the memory stores more images, and fails past a few images -
    sweep = L10B.capacity_table
    @test sweep.number_of_stored_images[1] == 1
    @test sweep.mean_recall_correlation[1] > 0.9
    @test sweep.mean_recall_correlation[end] < 0.9
    @test sweep.mean_recall_correlation[end] < sweep.mean_recall_correlation[1]
end

@testset "L10b check-in number" begin
    # the 300 digit images, in the order the lab lists them: the digits 0 to 9, each sorted by file name -
    files = String[]
    for digit ∈ 0:9
        folder = joinpath(WEEK10, "L10b", "data", "mnist", string(digit))
        for name ∈ sort(filter(f -> endswith(f, ".jpg"), readdir(folder)))
            push!(files, joinpath(folder, name))
        end
    end
    @test length(files) == 300
    image = Float64.(Gray.(load(files[checkin_case(4821, 300)])))
    @test L10B.checkin_number(4821) == round(mean(image), digits = 4)
    @test_throws ArgumentError L10B.checkin_number(0)
end

@testset "L10c example trains the digit autoencoder" begin
    @test L10C_EXAMPLE.loss_history[end] < L10C_EXAMPLE.loss_history[1]
    @test size(L10C_EXAMPLE.Z) == (2, size(L10C_EXAMPLE.X_train, 2))
end

@testset "L10d autoencoder reconstructs the faces better than the mean face" begin
    X = L10D.X
    @test size(X) == (4096, 400)
    autoencoder_error = mean((L10D.autoencoder(X) .- X) .^ 2)
    mean_face_error = mean((X .- mean(X, dims = 2)) .^ 2)
    @test autoencoder_error < mean_face_error
    @test L10D.reconstruction_error ≈ round(autoencoder_error, sigdigits = 3)
end

@testset "L10d check-in number" begin
    faces = CSV.read(joinpath(WEEK10, "L10d", "data", "olivetti_faces.csv"), DataFrame; header = false)
    @test size(faces) == (400, 4096)
    expected = round(mean(Vector{Float64}(faces[checkin_case(4821, 400), :])), digits = 4)
    @test L10D.checkin_number(4821) == expected
    @test_throws ArgumentError L10D.checkin_number(0)
end

@testset "week 10 lab structure" begin
    for path ∈ (L10B_PATH, L10D_PATH)
        s = lab_structure(path)
        @test s.activities == 3
        @test s.last_code_cell == CHECKIN_CELL
        @test s.outputs == 0
    end
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK10))
end
