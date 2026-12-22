# instructor/validation/run_bundle_labs.jl
#
# Runs every lab notebook of one week inside an extracted student bundle, the way a student runs the
# labs after unzipping a release. Run the script with the bundle's own environment:
#   julia --startup-file=no --project=<bundle root> instructor/validation/run_bundle_labs.jl <bundle root> <week>
#
# Each lab notebook runs with the check-in substitution, as in the week suites. A lab folder with
# src/Compute-solution.jl runs with that file preloaded, as the week 8 suite runs the L8d lab. For student
# notebooks that stop at a TODO, run the corresponding solution notebook.

include(joinpath(@__DIR__, "notebook_runner.jl"))

# the session code that the week suites type into the check-in cell -
const BUNDLE_CHECKIN = "session_code = 0" => "session_code = 4821"

# the L7b lab animates its samples when this switch is true; the week 7 suite turns it off -
const BUNDLE_NO_MOVIES = "do_I_want_to_see_a_movie = true" => "do_I_want_to_see_a_movie = false"

# the student lab notebooks that stop at their TODO cells -
const BUNDLE_STOPS_AT_TODO = [
    "CHEME-5820-L12b-Lab-ThrombinRNN-Spring-2027.ipynb",
    "CHEME-5820-L12d-Lab-LSTMBioreactor-Spring-2027.ipynb",
    "CHEME-5820-L13d-Lab-ReactorForecasts-Spring-2027.ipynb",
    "CHEME-5820-L14b-Lab-ContrastiveReactor-Spring-2027.ipynb",
    "CHEME-5820-L14d-Lab-ReactorJEPA-Spring-2027.ipynb",
    "CHEME-5820-L15d-Lab-BatchDecisions-Spring-2027.ipynb",
    "CHEME-5820-L16b-Lab-FeedPlanning-Spring-2027.ipynb",
]

"""
    run_bundle_labs(bundle_root::String, week::Int) -> Int

Run every lab notebook of week `week` in the extracted bundle at `bundle_root`. A lab notebook is a
notebook whose file name contains `-Lab-`. The function prints the run time of each notebook, and
throws the notebook's error when a cell fails.

### Arguments
- `bundle_root::String`: the folder that holds the extracted bundle's `Project.toml`.
- `week::Int`: the week number, for example `15`.

### Returns
- `Int`: the number of lab notebooks that ran.

### Throws
- `ArgumentError`: when the bundle has no folder for the week, or the week has no lab notebook.
"""
function run_bundle_labs(bundle_root::String, week::Int)::Int

    # find the week folder of the bundle -
    week_folder = joinpath(bundle_root, "weeks", "week-" * lpad(string(week), 2, "0"))
    if isdir(week_folder) == false
        throw(ArgumentError("the bundle has no folder $(week_folder)"))
    end

    # run the lab notebooks of each meeting folder, in teaching order -
    number_run = 0
    for meeting in sort(readdir(week_folder))
        meeting_folder = joinpath(week_folder, meeting)
        if isdir(meeting_folder) == false
            continue
        end
        for file in sort(readdir(meeting_folder))
            if endswith(file, ".ipynb") == false || occursin("-Lab-", file) == false
                continue
            end
            if file in BUNDLE_STOPS_AT_TODO
                println(rpad(file, 90), " skipped: stops at its TODO cells")
                continue
            end
            path = joinpath(meeting_folder, file)

            # the check-in substitution, and the movie switch when the notebook has one -
            substitutions = [BUNDLE_CHECKIN]
            if occursin(BUNDLE_NO_MOVIES.first, read(path, String))
                push!(substitutions, BUNDLE_NO_MOVIES)
            end

            # the solution of the student functions, when the lab ships one -
            preload = String[]
            solution = joinpath(meeting_folder, "src", "Compute-solution.jl")
            if isfile(solution)
                push!(preload, solution)
            end

            run_notebook_timed(path; substitutions = substitutions, preload = preload)
            number_run += 1
        end
    end
    if number_run == 0
        throw(ArgumentError("week $(week) of the bundle has no lab notebook"))
    end
    return number_run
end

# run the labs of the week named on the command line. The absolute path matters: include(...) reads a
# relative path from this script's folder, not from the bundle -
bundle_root = abspath(ARGS[1])
week = parse(Int, ARGS[2])
number_run = run_bundle_labs(bundle_root, week)
println("BUNDLE-LABS-OK week $(week): $(number_run) lab notebooks ran")
