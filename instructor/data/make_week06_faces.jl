# Instructor-only script: builds the folder weeks/week-06/L6a/images. Students never run it.
#
# Source: ../CHEME-5820-Instances/Spring-2026/CHEME-5820-Lectures-Spring-2026/lectures/week-6/L6c/images,
# 1,000 color face images of 200 × 200 pixels, about 44 MB. The whole folder is too large for the week 6
# bundle.
#
# The script copies the first 250 files in readdir order (sorted by name as text: 1.png, 10.png,
# 100.png, 1000.png, 101.png, ...). The L6a example numbers the images in that order, so its image
# keys 1 to 250 point to the same images as in the full folder.
#
# Run from the repository root:
#   julia --startup-file=no --project=. instructor/data/make_week06_faces.jl

const SOURCE = normpath(joinpath(@__DIR__, "..", "..", "..", "CHEME-5820-Instances", "Spring-2026",
    "CHEME-5820-Lectures-Spring-2026", "lectures", "week-6", "L6c", "images"))
const TARGET = normpath(joinpath(@__DIR__, "..", "..", "weeks", "week-06", "L6a", "images"))
const NUMBER_OF_IMAGES = 250

"""
    copy_faces(source::String, target::String, number_of_images::Int)

Copy the first `number_of_images` files of `source`, in readdir order, into `target`.
"""
function copy_faces(source::String, target::String, number_of_images::Int)
    files = readdir(source)
    mkpath(target)
    for k ∈ 1:number_of_images
        cp(joinpath(source, files[k]), joinpath(target, files[k]); force = true)
    end
    println("copied $(number_of_images) images to $(target)")
end

copy_faces(SOURCE, TARGET, NUMBER_OF_IMAGES)
