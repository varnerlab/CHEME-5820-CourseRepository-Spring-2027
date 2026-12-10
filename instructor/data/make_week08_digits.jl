# Instructor-only script: builds weeks/week-08/data/mnist-digits-3000.jld2. Students never run it.
#
# Source: ../VLDataScienceMachineLearningPackage.jl/src/data/images-mnist-digits/{0..9}/, the folders
# of 28 × 28 grayscale MNIST images that the earlier course package shipped (at least 3,795 per digit).
#
# For each digit, the script takes the first 3,000 image files in sorted name order, the order of
# make_week03_digits.jl, so that the first 1,000 images of each digit match the week 3 file. It
# stores the pixels as UInt8 (0 is black, 255 is white) under "images" and the digits under
# "labels"; the week 8 file has no "split" key. The L8a example reads 3,000 images of each digit.
#
# Run from the repository root:
#   julia --startup-file=no --project=. instructor/data/make_week08_digits.jl

include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using FileIO, JLD2, Images

const SOURCE = normpath(joinpath(@__DIR__, "..", "..", "..", "VLDataScienceMachineLearningPackage.jl",
    "src", "data", "images-mnist-digits"))
const TARGET = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-08", "data", "mnist-digits-3000.jld2"))
const PER_DIGIT = 3000

"""
    make_digits(source::String, target::String)

Read 3,000 images of each digit from `source` and save the images and labels to `target`.
"""
function make_digits(source::String, target::String)
    images = zeros(UInt8, 28, 28, 10 * PER_DIGIT)
    labels = zeros(Int, 10 * PER_DIGIT)
    index = 0
    for digit ∈ 0:9
        # the image files only, in sorted name order (the folders also hold hidden checkpoint folders) -
        files = String[]
        for name ∈ sort(readdir(joinpath(source, string(digit))))
            if endswith(name, ".jpg")
                push!(files, name)
            end
        end
        for n ∈ 1:PER_DIGIT
            index += 1
            image = Gray.(load(joinpath(source, string(digit), files[n])))
            if size(image) != (28, 28)
                error("$(files[n]) is not 28 × 28")
            end
            for i ∈ 1:28
                for j ∈ 1:28
                    images[i, j, index] = reinterpret(UInt8, gray(image[i, j]))
                end
            end
            labels[index] = digit
        end
    end
    mkpath(dirname(target))
    jldsave(target; images = images, labels = labels)
    println("wrote $(target): $(filesize(target)) bytes")
end

make_digits(SOURCE, TARGET)
