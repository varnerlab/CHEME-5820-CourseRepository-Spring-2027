# Instructor-only script: builds weeks/week-05/data/usps-digits.jld2 and its copy
# weeks/week-07/data/usps-digits.jld2. Students never run it.
#
# Source: ../VLDataScienceMachineLearningPackage.jl/src/data/usps-labels-numbers.data, the 7,291 USPS
# handwritten digits that the earlier course package shipped as text. Each line holds a label (1 to
# 10, for the digits 0 to 9) and 256 index:value fields, the gray levels of a 16 × 16 image from -1
# to 1 with six decimals.
#
# The script keeps every record. It stores each gray level times 10⁶ as an Int32 ("pixels",
# 256 × 7,291) and the digit 0 to 9 ("labels"), so that MyUSPSHandwrittenDigitImageDataset(path)
# returns exactly the values of the text file. The L5d and L7b labs read the week copies.
#
# Run from the repository root:
#   julia --startup-file=no --project=. instructor/data/make_usps_digits.jl

include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using JLD2

const SOURCE = normpath(joinpath(@__DIR__, "..", "..", "..", "VLDataScienceMachineLearningPackage.jl",
    "src", "data", "usps-labels-numbers.data"))
const TARGETS = [
    normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-05", "data", "usps-digits.jld2")),
    normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-07", "data", "usps-digits.jld2")),
]

"""
    make_usps(source::String, targets::Vector{String})

Read every record of the USPS text file `source`, and save the pixels and labels to each target.
"""
function make_usps(source::String, targets::Vector{String})
    lines = readlines(source)
    pixels = zeros(Int32, 256, length(lines))
    labels = zeros(Int, length(lines))
    for (k, line) ∈ enumerate(lines)
        fields = split(line, " ")
        labels[k] = parse(Int, fields[1]) - 1 # the file numbers the digits 0 to 9 as 1 to 10
        for field ∈ fields[2:end]
            if !isempty(field)
                key, value = split(field, ":")
                x = parse(Float64, value)
                stored = round(Int32, x * 1.0e6)
                if stored / 1.0e6 != x # every value has six decimals, so it must come back exactly
                    error("record $(k), pixel $(key): $(value) does not round-trip through Int32")
                end
                pixels[parse(Int, key), k] = stored
            end
        end
    end
    for target ∈ targets
        mkpath(dirname(target))
        jldsave(target; pixels = pixels, labels = labels)
        println("wrote $(target): $(filesize(target)) bytes")
    end
end

make_usps(SOURCE, TARGETS)
