# instructor/validation/week-05/runtests.jl
#
# Runs every week 5 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-05/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using DataFrames, Random, Statistics

const WEEK05 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-05"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables -
const L5A_LECTURE = run_notebook_timed(joinpath(WEEK05, "L5a", "CHEME-5820-L5a-Lecture-KNNClassification-Spring-2027.ipynb"))
const L5A_EXAMPLE = run_notebook_timed(joinpath(WEEK05, "L5a", "CHEME-5820-L5a-Example-KernelizedKNN-Spring-2027.ipynb"))
const L5A_ADVANCED = run_notebook_timed(joinpath(WEEK05, "L5a", "CHEME-5820-L5a-Advanced-ConcentrationOfDistances-Spring-2027.ipynb"))
const L5B = run_notebook_timed(joinpath(WEEK05, "L5b", "CHEME-5820-L5b-Lab-KNNBiodegradation-Spring-2027.ipynb");
    substitutions = CHECKIN)
const L5B_NUMBER = L5B.checkin_number(4821)

# The L5c example picks its stored images with rand, so the suite seeds the random number generator first -
const L5C_LECTURE = run_notebook_timed(joinpath(WEEK05, "L5c", "CHEME-5820-L5c-Lecture-ClassicalHopfieldNetworks-Spring-2027.ipynb"))
Random.seed!(1234)
const L5C_EXAMPLE = run_notebook_timed(joinpath(WEEK05, "L5c", "CHEME-5820-L5c-Example-ClassicalHopfieldNetworks-Spring-2027.ipynb"))
const L5C_PROOF = run_notebook_timed(joinpath(WEEK05, "L5c", "CHEME-5820-L5c-Advanced-HebbianLearningProof-Spring-2027.ipynb"))
const L5C_VERIFICATION = run_notebook_timed(joinpath(WEEK05, "L5c", "CHEME-5820-L5c-Advanced-ConvergenceVerification-Spring-2027.ipynb"))
const L5D_PATH = joinpath(WEEK05, "L5d", "CHEME-5820-L5d-Lab-HopfieldClassifier-Spring-2027.ipynb")
const L5D_SOLUTION_PATH = joinpath(WEEK05, "L5d", "CHEME-5820-L5d-Lab-HopfieldClassifierSolution-Spring-2027.ipynb")
const L5D = run_notebook_timed(L5D_PATH; substitutions = CHECKIN)
const L5D_SOLUTION = run_notebook_timed(L5D_SOLUTION_PATH; substitutions = CHECKIN)

@testset "L5a kernelized KNN votes with the most similar neighbors" begin
    test = L5A_EXAMPLE.test
    model = L5A_EXAMPLE.model
    accuracy = sum(L5A_EXAMPLE.ŷ_KNN .== L5A_EXAMPLE.y_KNN) / length(L5A_EXAMPLE.y_KNN)

    # the 2026 example ranked the RBF similarity as a distance, so it voted with the farthest neighbors -
    farthest = zeros(size(test, 1))
    for i ∈ 1:size(test, 1)
        farthest[i] = classify(test[i, 1:2], model; reverse = false)
    end
    accuracy_farthest = sum(farthest .== test[:, 3]) / size(test, 1)
    @test accuracy > accuracy_farthest
    @test accuracy > 0.75
end

@testset "L5b KNN biodegradation lab" begin
    qsar = MyQSARBiodegradationDataset()

    # Class 2 marks the 356 readily biodegradable chemicals, which the lab labels 1 -
    labels = vcat([row.y for row in L5B.training], [row.y for row in L5B.test])
    @test length(labels) == 1055
    @test count(labels .== 1) == 356
    @test count(labels .== 1) == count(qsar.Class .== 2)

    # the sweep table is sorted by accuracy, best first -
    results = L5B.knn_sweep_results
    @test issorted(results.accuracy, rev = true)
    @test results.accuracy[1] == maximum(results.accuracy)
    @test 0 < L5B.accuracy_KNN <= 1

    # the check-in number: descriptor V1 of one chemical -
    @test L5B_NUMBER == round(qsar[checkin_case(4821, 1055), :V1]; digits = 3)
    @test_throws ArgumentError L5B.checkin_number(0)
end

@testset "L5c example recovers each stored image from its corrupted start" begin
    model = L5C_EXAMPLE.model
    number_of_pixels = L5C_EXAMPLE.number_of_pixels
    @test size(model.memories) == (number_of_pixels, L5C_EXAMPLE.number_of_images_to_memorize)

    # corrupt each memory as the example does: keep the first 20% of the pixels, set the rest to -1 -
    number_of_pixels_to_corrupt = round(Int, (1 - 0.20) * number_of_pixels)
    start = (number_of_pixels - number_of_pixels_to_corrupt) + 1
    for k ∈ 1:size(model.memories, 2)
        memory = model.memories[:, k]
        sₒ = copy(memory)
        sₒ[start:end] .= -1
        frames, energydictionary = recover(model, sₒ, model.energy[k];
            maxiterations = 25 * number_of_pixels, patience = 2 * number_of_pixels)
        best_key = argmin(key -> energydictionary[key], collect(keys(energydictionary)))
        @test frames[best_key] == memory
    end
end

@testset "L5d Hopfield classifier lab" begin
    for lab in (L5D, L5D_SOLUTION)
        labels = lab.test_labels
        @test length(lab.hebbian_predicted_labels) == length(labels)
        @test length(lab.pinv_predicted_labels) == length(labels)
        @test lab.hebbian_accuracy == mean(lab.hebbian_predicted_labels .== labels)
        @test lab.pinv_accuracy == mean(lab.pinv_predicted_labels .== labels)

        # the pseudo-inverse weights classify the unseen test images better than the Hebbian weights -
        @test lab.pinv_accuracy > lab.hebbian_accuracy
    end
end

@testset "L5d check-in number" begin
    usps = MyUSPSHandwrittenDigitImageDataset(joinpath(WEEK05, "data", "usps-digits.jld2"))
    record = checkin_case(4821, 7291)
    expected = round(sum(usps.records[record]); digits = 3)
    @test L5D.checkin_number(4821) == expected
    @test L5D_SOLUTION.checkin_number(4821) == expected
    @test_throws ArgumentError L5D.checkin_number(0)
end

@testset "L5d lab structure" begin
    for path in (L5D_PATH, L5D_SOLUTION_PATH)
        structure = lab_structure(path)
        @test structure.activities == 3
        @test structure.last_code_cell == CHECKIN_CELL
        @test structure.outputs == 0
    end
end

@testset "week 5 keeps the fixes to the 2026 nearest-neighbor text" begin
    for name in readdir(joinpath(WEEK05, "L5a"))
        if endswith(name, ".ipynb")
            text = read(joinpath(WEEK05, "L5a", name), String)
            @test !occursin("CHEME-5660-L7a", text)
            @test !occursin("Kernerlized", text)
            @test !occursin("src/Compute.jl", text)
        end
    end
    for meeting in ("L5a", "L5b")
        for (root, _, names) in walkdir(joinpath(WEEK05, meeting))
            for name in names
                if endswith(name, ".ipynb") || endswith(name, ".jl")
                    text = read(joinpath(root, name), String)
                    @test !occursin("Spring 2026", text)
                    @test !occursin("Spring-2026", text)
                    @test !occursin("pwd()", text)
                    @test !occursin("varnerlab.github.io/VLDataScienceMachineLearningPackage.jl", text)
                end
            end
        end
    end
    lecture = read(joinpath(WEEK05, "L5a", "CHEME-5820-L5a-Lecture-KNNClassification-Spring-2027.ipynb"), String)
    @test !occursin("mC + 1", lecture) # K = mC + 1 does not rule out ties for three or more classes
    @test !occursin("1053964) is a", lecture) # the background sentence names its subject
end

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK05))
end
