using Documenter
using VLDataScienceMachineLearningPackage
using TOML

# The course identity (title, term, and GitHub repository) comes from course.toml -
course = TOML.parsefile(joinpath(@__DIR__, "..", "course.toml"))
title = course["title"]
term = course["term"]
repository = course["repository"]
owner, repository_name = split(repository, "/")

DocMeta.setdocmeta!(
    VLDataScienceMachineLearningPackage,
    :DocTestSetup,
    :(using VLDataScienceMachineLearningPackage);
    recursive = true,
)

makedocs(
    sitename = "$(title) - $(term)",
    authors = "Jeffrey Varner",
    modules = [VLDataScienceMachineLearningPackage],
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://$(owner).github.io/$(repository_name)",
        edit_link = "main",
        # The library page holds every docstring of the course package on one page, about
        # 490 KiB. Documenter's default limit is 200 KiB, so we raise it to 1 MiB.
        size_threshold = 1024 * 1024,
        size_threshold_warn = 512 * 1024,
    ),
    pages = [
        "Home" => "index.md",
        "Library" => "library.md",
    ],
    checkdocs = :exports,
    warnonly = true,
)

deploydocs(
    repo = "github.com/$(repository).git",
    devbranch = "main",
    push_preview = false,
)
