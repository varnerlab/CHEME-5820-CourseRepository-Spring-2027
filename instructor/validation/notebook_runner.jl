# Shared notebook runner for the weekly validation suites.
#
# Each week's runtests.jl calls run_notebook to execute a notebook's code cells in order,
# the way a student runs them in VS Code, and then tests the variables the notebook made.

import JSON  # reads the notebook file
import REPL  # REPL.softscope applies Jupyter's scoping rules to each cell

# Plots draw without a display window during validation -
ENV["GKSwstype"] = "100"

"""
    run_notebook(path; substitutions = Pair{String,String}[], preload = String[]) -> Module

Run the code cells of the notebook at `path`, in order, inside a new module, and return that
module so that a test can read the notebook's variables, for example `workspace.total`.

Arguments:
- `path::AbstractString`: the notebook file (`.ipynb`).
- `substitutions::Vector{Pair{String,String}}`: text replacements applied to every code cell before
  it runs, for example `["session_code = 0" => "session_code = 4821"]`. A left side that matches
  no code cell throws an `ArgumentError`, so that a renamed variable cannot skip a substitution.
- `preload::Vector{String}`: files included into the module before the first cell runs. A lab's
  validation preloads `src/Compute-solution.jl`, so that the lab's `Include.jl` skips the student file.

Returns:
- `Module`: the module that holds every variable the notebook defined.
"""
function run_notebook(path::AbstractString;
    substitutions::Vector{Pair{String,String}} = Pair{String,String}[],
    preload::Vector{String} = String[])::Module

    # Read the code cells and apply the substitutions -
    notebook = JSON.parsefile(path)
    sources = String[]
    for cell in notebook["cells"]
        if cell["cell_type"] == "code"
            push!(sources, join(cell["source"]))
        end
    end
    for (old_text, new_text) in substitutions
        matched = false
        for index in eachindex(sources)
            if occursin(old_text, sources[index])
                sources[index] = replace(sources[index], old_text => new_text)
                matched = true
            end
        end
        if matched == false
            throw(ArgumentError("the substitution \"$(old_text)\" matches no code cell of $(basename(path))"))
        end
    end

    # Make a fresh module with its own include, so that a cell's include(...) resolves files
    # relative to the notebook folder. From Julia 1.14 on, a new module already has one -
    workspace = Module(:NotebookValidation)
    if !isdefined(workspace, :include)
        Core.eval(workspace, :(include(path::AbstractString) = Base.include(@__MODULE__, path)))
    end
    for file in preload
        Base.include(workspace, file)
    end

    # Run each cell with Jupyter's soft scope, so that a top-level loop can update a global -
    for (index, source) in enumerate(sources)
        Base.include_string(REPL.softscope, workspace, source,
            joinpath(dirname(path), "validation-cell-$(index).jl"))
    end
    return workspace
end

"""
    run_notebook_timed(path; substitutions = Pair{String,String}[], preload = String[]) -> Module

Run the notebook at `path` with `run_notebook`, then print the notebook's file name and its run time
in seconds. The week suites of weeks 5 to 15 call this function, so that the release report can list
every notebook that takes more than five minutes.

Arguments:
- `path::AbstractString`: the notebook file (`.ipynb`).
- `substitutions::Vector{Pair{String,String}}`: passed to `run_notebook`.
- `preload::Vector{String}`: passed to `run_notebook`.

Returns:
- `Module`: the module that holds every variable the notebook defined.
"""
function run_notebook_timed(path::AbstractString;
    substitutions::Vector{Pair{String,String}} = Pair{String,String}[],
    preload::Vector{String} = String[])::Module
    workspace = Module(:NotebookValidation)
    seconds = @elapsed begin
        workspace = run_notebook(path; substitutions = substitutions, preload = preload)
    end
    println(rpad(basename(path), 90), lpad(string(round(seconds; digits = 1)), 8), " s")
    return workspace
end

"""
    hidden_week_files(folder) -> Vector{String}

List the files under `folder` that git ignores, other than files in the `tmp/` and `frames/` output
folders and the macOS `.DS_Store` files. A notebook that reads an ignored file runs on the computer
that built the week, but fails after `git pull` on any other computer. Each week suite tests that
this list is empty after its notebooks have run.

Arguments:
- `folder::AbstractString`: a week folder, for example `weeks/week-05`, inside a git repository.

Returns:
- `Vector{String}`: the ignored files, with paths relative to `folder`.
"""
function hidden_week_files(folder::AbstractString)::Vector{String}
    output = read(`git -C $(folder) ls-files --others --ignored --exclude-standard -- .`, String)
    hidden = String[]
    for line in split(output, '\n'; keepempty = false)
        parts = split(line, '/')
        folders = parts[1:(end - 1)]
        if ("tmp" in folders) || ("frames" in folders) || (parts[end] == ".DS_Store")
            continue # an output folder of a notebook, or a Finder file: neither is read by a notebook
        end
        push!(hidden, String(line))
    end
    return hidden
end

# The last code cell of every lab, word for word (AGENTS.md) -
const CHECKIN_CELL = "session_code = 0; # TODO: replace 0 with the four-digit session code on the board\n" *
    "checkin_number(session_code) # type this number into the lab check-in on Canvas"

"""
    lab_structure(path) -> NamedTuple

Read the parts of a lab notebook that every lab must have, without running the notebook. A week
suite tests a student notebook this way when its TODO cells keep it from running to the end.

Arguments:
- `path::AbstractString`: the lab notebook file (`.ipynb`).

Returns:
- `NamedTuple` with the fields:
  - `activities::Int`: the number of markdown cells that start with the discussion activity label.
  - `last_code_cell::String`: the source of the last code cell, without trailing whitespace.
  - `outputs::Int`: the number of saved outputs over all code cells.
"""
function lab_structure(path::AbstractString)::NamedTuple
    notebook = JSON.parsefile(path)
    activities = 0
    last_code_cell = ""
    outputs = 0
    for cell in notebook["cells"]
        source = join(cell["source"])
        if cell["cell_type"] == "markdown"
            if startswith(strip(source), "> __Discussion activity (pairs, 3 minutes):__")
                activities += 1
            end
        elseif cell["cell_type"] == "code"
            last_code_cell = rstrip(source)
            outputs += length(cell["outputs"])
        end
    end
    return (activities = activities, last_code_cell = String(last_code_cell), outputs = outputs)
end
