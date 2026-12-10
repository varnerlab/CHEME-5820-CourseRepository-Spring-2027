# Check the check-in numbers in a Canvas lab check-in export.
#
# Usage, from the repository root:
#   julia --startup-file=no --project=. instructor/checkin/check.jl <meeting> <session code> <Canvas export .csv>
# for example
#   julia --startup-file=no --project=. instructor/checkin/check.jl L1d 4821 ~/Downloads/L1d-student-analysis.csv
#
# The script computes the check-in number that the lab's last cell prints for the session code, and
# compares it with each student's answer. It writes <export name>-checked.csv next to the export.
# Keep the export outside the repository, because it holds student names.

include(joinpath(@__DIR__, "..", "..", "Include.jl"))
using CSV, DataFrames

const CHECKIN_REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const CHECKIN_TOLERANCE = 0.0005 # check-in numbers are rounded to 3 decimals

"""
    expected_number(repository_root::AbstractString, meeting::AbstractString, session_code::Integer) -> Float64

Compute the check-in number that the last cell of a lab prints for a session code. The function
finds the one folder `weeks/week-*/<meeting>` under `repository_root`, includes the lab's
`Include.jl`, and calls the lab's `checkin_number(session_code)` function.

### Throws
- `ArgumentError`: when no folder, or more than one folder, has the meeting's name.
"""
function expected_number(repository_root::AbstractString, meeting::AbstractString, session_code::Integer)::Float64

    # find the meeting folder -
    folders = String[]
    weeks_folder = joinpath(repository_root, "weeks")
    if isdir(weeks_folder)
        for week in readdir(weeks_folder)
            candidate = joinpath(weeks_folder, week, meeting)
            if startswith(week, "week-") && isdir(candidate)
                push!(folders, candidate)
            end
        end
    end
    if length(folders) != 1
        throw(ArgumentError("found $(length(folders)) folders for the meeting $(meeting); expected exactly one"))
    end

    # load the lab, then call its checkin_number function. The function is defined after this
    # function was compiled, so the call goes through invokelatest -
    Base.include(Main, joinpath(folders[1], "Include.jl"))
    checkin_number = Base.invokelatest(getproperty, Main, :checkin_number)
    return Float64(Base.invokelatest(checkin_number, session_code))
end

"""
    parse_answer(text) -> Union{Float64,Nothing}

Read the number in one Canvas essay answer. The Canvas editor can wrap an answer in HTML, for
example `<p>688.714&nbsp;</p>`, so the function removes the HTML tags and the non-breaking spaces
first. The function then collects every number in the answer, with its sign.

### Returns
- `Float64`: the number, when the answer holds exactly one number.
- `nothing`: when the answer is missing, holds no number, or holds more than one number.
"""
function parse_answer(text)::Union{Float64,Nothing}
    if ismissing(text)
        return nothing
    end

    # remove the HTML tags and the non-breaking spaces that the Canvas editor adds -
    cleaned = replace(string(text), r"<[^>]*>" => " ")
    cleaned = replace(cleaned, "&nbsp;" => " ", "&#160;" => " ", "\u00a0" => " ")

    # collect every number in the answer, with its sign -
    numbers = Float64[]
    for found in eachmatch(r"-?(?:\d+(?:\.\d+)?|\.\d+)", cleaned)
        push!(numbers, parse(Float64, found.match))
    end

    # the answer is readable when it holds exactly one number -
    if length(numbers) != 1
        return nothing
    end
    return numbers[1]
end

"""
    find_answer_column(table::DataFrame) -> String

Find the column of a Canvas export that holds the answers to the question "Check-in number: ...".

### Throws
- `ArgumentError`: when no column, or more than one column, names the check-in number.
"""
function find_answer_column(table::DataFrame)::String
    columns = String[]
    for name in names(table)
        if occursin("check-in number", lowercase(name))
            push!(columns, name)
        end
    end
    if length(columns) != 1
        throw(ArgumentError("found $(length(columns)) columns that name the check-in number; expected exactly one"))
    end
    return columns[1]
end

"""
    check_export(export_path::AbstractString, expected::Float64) -> DataFrame

Compare each student's check-in number in a Canvas export with the expected number.

### Returns
- `DataFrame`: one row per student, with the columns `name`, `submitted` (the answer as typed),
  `readable` (`true` when the answer holds exactly one number), and `matches` (`true` when that
  number is within `0.0005` of `expected`).
"""
function check_export(export_path::AbstractString, expected::Float64)::DataFrame
    table = CSV.read(export_path, DataFrame; types = String)
    answer_column = find_answer_column(table)
    result = DataFrame(name = String[], submitted = Union{String,Missing}[], readable = Bool[], matches = Bool[])
    for row in eachrow(table)
        answer = parse_answer(row[answer_column])
        readable = false
        matches = false
        if answer !== nothing
            readable = true
            if abs(answer - expected) <= CHECKIN_TOLERANCE
                matches = true
            end
        end
        push!(result, (name = string(row["name"]), submitted = row[answer_column], readable = readable,
            matches = matches))
    end
    return result
end

"""
    main(arguments::Vector{String})

Check a Canvas export from the command line. The arguments are the meeting (for example `L1d`), the
session code, and the path of the Canvas export.
"""
function main(arguments::Vector{String})
    usage = "usage: julia --startup-file=no --project=. instructor/checkin/check.jl <meeting> <session code> <Canvas export .csv>"
    if length(arguments) != 3
        println(usage)
        return nothing
    end
    meeting = arguments[1]
    session_code = parse(Int, arguments[2])
    export_path = abspath(arguments[3])

    # the export holds student names, so it must stay outside the repository -
    if startswith(realpath(export_path), realpath(CHECKIN_REPOSITORY_ROOT) * "/")
        throw(ArgumentError("move the Canvas export outside the repository, because it holds student names"))
    end

    expected = expected_number(CHECKIN_REPOSITORY_ROOT, meeting, session_code)
    result = check_export(export_path, expected)
    output_path = joinpath(dirname(export_path), splitext(basename(export_path))[1] * "-checked.csv")
    CSV.write(output_path, result)
    println("$(meeting): $(count(result.matches)) of $(nrow(result)) check-in numbers match $(expected).")
    println("$(count(.!result.readable)) answers hold no number or more than one number; read them by hand.")
    println("Wrote $(output_path)")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
