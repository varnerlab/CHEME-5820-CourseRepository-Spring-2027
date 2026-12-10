# instructor/validation/week-05/runtests.jl
#
# Runs every week 5 notebook from top to bottom and tests the results.
#   julia --startup-file=no --project=. instructor/validation/week-05/runtests.jl

include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "Include.jl")) # the course package, for the expected values
using Test
using Random, Statistics

const WEEK05 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-05"))
const CHECKIN = ["session_code = 0" => "session_code = 4821"]

# Run every notebook at the top level, before the test sets read its variables. The L5c example
# picks its stored images with rand, so the suite seeds the random number generator first -
const L5C_LECTURE = run_notebook_timed(joinpath(WEEK05, "L5c", "CHEME-5820-L5c-Lecture-ClassicalHopfieldNetworks-Spring-2027.ipynb"))
Random.seed!(1234)
const L5C_EXAMPLE = run_notebook_timed(joinpath(WEEK05, "L5c", "CHEME-5820-L5c-Example-ClassicalHopfieldNetworks-Spring-2027.ipynb"))
const L5C_PROOF = run_notebook_timed(joinpath(WEEK05, "L5c", "CHEME-5820-L5c-Advanced-HebbianLearningProof-Spring-2027.ipynb"))
const L5C_VERIFICATION = run_notebook_timed(joinpath(WEEK05, "L5c", "CHEME-5820-L5c-Advanced-ConvergenceVerification-Spring-2027.ipynb"))
const L5D_PATH = joinpath(WEEK05, "L5d", "CHEME-5820-L5d-Lab-HopfieldClassifier-Spring-2027.ipynb")
const L5D_SOLUTION_PATH = joinpath(WEEK05, "L5d", "CHEME-5820-L5d-Lab-HopfieldClassifierSolution-Spring-2027.ipynb")
const L5D = run_notebook_timed(L5D_PATH; substitutions = CHECKIN)
const L5D_SOLUTION = run_notebook_timed(L5D_SOLUTION_PATH; substitutions = CHECKIN)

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

@testset "no week file is hidden from git" begin
    @test isempty(hidden_week_files(WEEK05))
end
