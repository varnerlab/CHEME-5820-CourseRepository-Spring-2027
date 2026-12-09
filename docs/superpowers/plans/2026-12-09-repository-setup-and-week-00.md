# Repository Setup, Lab Check-in, and Week 0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the empty CHEME 5820 Spring 2027 folder into a working course repository, copied
from the CHEME 5800 Fall 2026 setup, with the lab check-in tools and a validated week 0 bundle.

**Architecture:** Copy the CHEME 5800 setup, and move its course-specific names into one settings
file, `course.toml`, that the bundle builder and the documentation build read. The Julia bootstrap
uses course-neutral constant names. A shared notebook runner executes notebook cells in validation,
and a check-in helper in the course package turns a session code into one case of a lab's data.

**Tech Stack:** Julia 1.12 (Pkg, Test, JSON, CSV, DataFrames, Documenter), Python 3.11 (unittest,
tomllib), GitHub Actions, git.

**Spec:** `docs/superpowers/specs/2026-12-09-spring-2027-course-design.md`, Sections 3, 5.4, and 7.

**Source repository (read-only):** `../CHEME-5800-CourseRepository-Fall-2026`, called "the CHEME
5800 repository" below. Copy from it; never edit it.

## Global Constraints

- Julia 1.12, one pinned environment at the repository root; no meeting folder has its own
  `Project.toml`.
- Meetings `a` and `c` are lectures; meetings `b` and `d` are labs.
- Notebook names: `CHEME-5820-L{n}{x}-{Kind}-{Topic}-Spring-2027.ipynb`, where the kind is Lecture,
  Example, Advanced, Derivation, Algorithm, or Lab. Week 0 uses `CHEME-5820-W0a-...-Spring-2027.ipynb`.
- Course identity: number `5820`, title `CHEME 5820`, term `Spring 2027`, full name "Machine
  Learning and Artificial Intelligence Methods for Engineers", repository
  `varnerlab/CHEME-5820-CourseRepository-Spring-2027`.
- Nothing secret is committed: no session codes, no API keys, no Canvas exports or student names.
- Student-facing text (READMEs, notebooks, Canvas text) follows the writing rules in
  `~/.claude/CLAUDE.md`: name things explicitly, no sentence starts with a backticked name, no
  equations in READMEs, "You will..." for student tasks, no jargon a student would not know.
- Student code is plain course-style Julia: documented top-level functions, explicit loops and
  if-blocks, comments on each step; no inner functions, closures, `do` blocks, ternary chains, or
  `x || throw` / `&& return` one-liners.
- Commit locally at the end of each task. Never push and never tag without the instructor's
  explicit go-ahead.

## Review Focus

1. **Teaching laptop:** a fresh `git clone` on another computer must run every week-0 check with
   nothing copied by hand. Task 7 clones the repository into a temporary folder and runs the
   validation there.
2. **Setup cell run twice:** a student reruns the first cell of a notebook in the same kernel; the
   second run must not error. Task 1's bootstrap test includes `Include.jl` twice.
3. **Placeholder session code left in place:** a student runs the check-in cell with
   `session_code = 0`, or types a three- or five-digit number; the student must get a message that
   names the four-digit code on the board, not a wrong number. Task 4 tests `0`, `999`, and `10000`.
4. **Messy Canvas answers:** an essay answer arrives as `<p> 688.714 </p>`, with spaces, or as text;
   the checker must read the number when there is one and mark the answer unreadable otherwise,
   never crash. Task 4 tests all three.
5. **Course names left from CHEME 5800:** a copied file still says "CHEME 4800/5800" or "Fall 2026"
   and ends up in a student bundle. Task 2 tests the bundle README, and Task 7 searches the built
   bundle for both strings.

---

### Task 1: Repository skeleton and the pinned environment

**Files:**
- Create (copy from the CHEME 5800 repository, unchanged): `LICENSE`, `instructor/FIGURE-THEMES.md`,
  `code/Project.toml`, `code/src/` (whole folder), `Manifest.toml`, `Project.toml`
- Create (copy as a symbolic link): `.agents/skills/notebook-polish` →
  `../../../CHEME-5660-CourseRepository-Fall-2026/.agents/skills/notebook-polish`
- Create (copy, then edit): `.gitignore`, `AGENTS.md`, `CLAUDE.md`, `Include.jl`
- Test: `instructor/validation/test_bootstrap.jl`

**Interfaces:**
- Produces: the root `Include.jl` defines `COURSE_ROOT::String`, `COURSE_PROJECT::String`, and
  `COURSE_BOOTSTRAP_LOADED::Bool`, activates the root environment, runs `Pkg.instantiate()`, and
  loads `VLDataScienceMachineLearningPackage`. Every meeting `Include.jl` in later tasks checks
  `COURSE_BOOTSTRAP_LOADED` and `COURSE_PROJECT`, exactly as the CHEME 5800 meeting files check
  `CHEME5800_BOOTSTRAP_LOADED` and `CHEME5800_PROJECT`.

- [ ] **Step 1: Initialize git**

Run: `git init -b main && git remote add origin https://github.com/varnerlab/CHEME-5820-CourseRepository-Spring-2027.git`
Expected: `git status` shows `docs/` untracked on branch `main`. Do not push.

- [ ] **Step 2: Write the failing test**

```julia
# instructor/validation/test_bootstrap.jl
# Run without --project, so the test also shows that Include.jl activates the root environment.
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
include(joinpath(@__DIR__, "..", "..", "Include.jl")) # a student reruns the setup cell
using Test

@testset "root bootstrap" begin
    root = normpath(joinpath(@__DIR__, "..", ".."))
    @test normpath(COURSE_ROOT) == normpath(root)
    @test normpath(Base.active_project()) == normpath(joinpath(root, "Project.toml"))
    @test COURSE_BOOTSTRAP_LOADED
    @test isdefined(Main, :VLDataScienceMachineLearningPackage)
end

@testset "environment pins" begin
    project = Pkg.TOML.parsefile(COURSE_PROJECT)
    @test !haskey(project["deps"], "FredAPI") # the CHEME 5800 economic-data lab is not in this course
    @test project["compat"]["julia"] == "1.12"
end
```

- [ ] **Step 3: Run the test to see it fail**

Run: `julia --startup-file=no instructor/validation/test_bootstrap.jl`
Expected: FAIL, `SystemError: opening file ".../Include.jl": No such file or directory`.

- [ ] **Step 4: Copy the files and make the edits**

- `Include.jl`: copy, then rename `CHEME5800_ROOT` → `COURSE_ROOT`, `CHEME5800_PROJECT` →
  `COURSE_PROJECT`, `CHEME5800_BOOTSTRAP_LOADED` → `COURSE_BOOTSTRAP_LOADED`; first comment line
  becomes `# Shared bootstrap for CHEME 5820 Spring 2027.`; drop the "including L4c shortest
  paths" note on the `using` line.
- `Project.toml` and `Manifest.toml`: copy, then run
  `julia --startup-file=no --project=. -e 'using Pkg; Pkg.rm("FredAPI")'`.
- `.gitignore`: copy, then delete the `slide-trial` line. Add `*-checked.csv` so that a check-in
  result can never be committed.
- `AGENTS.md`: copy; replace "Keep CHEME 5800's separate requirements" with "Keep CHEME 5820's
  separate requirements"; append the two sections below, word for word.
- `CLAUDE.md`: copy; replace "The guide records the decisions and reference notebooks for both
  CHEME 5660 and CHEME 5800." with "The guide records the decisions and reference notebooks for
  CHEME 5660 and CHEME 5800, and CHEME 5820 follows it."

```markdown
## Student work in labs

New labs and the reworked L3b lab put student code in `src/Compute.jl`, with the reference
solution in `src/Compute-solution.jl` and tests in the week's validation. Kept 2026 labs keep their
2026 form. The design is Section 5.4 of
`docs/superpowers/specs/2026-12-09-spring-2027-course-design.md`.

## Lab discussion activities and check-in

Every lab notebook except the L1b setup lab, kept labs included, has exactly three discussion
activities. Every lab notebook ends with a check-in cell; the L1b check-in asks for the result of
the system check in place of the discussion activities.

- The three activities come in this order: Predict (before a task runs), Check (one number on the
  screen after the task runs), and Explain (at the end, out loud to a partner and then in the
  check-in).
- Each activity is one markdown cell that starts with `> __Discussion activity (pairs, 3 minutes):__`.
- The last code cell sets `session_code = 0` with a TODO comment and calls the lab's
  `checkin_number(session_code)` function from `src/CheckIn.jl`.
- Session codes never go in the repository. Each code lives in Canvas as the access code of the
  lab's check-in quiz.
```

- [ ] **Step 5: Run the test to see it pass**

Run: `julia --startup-file=no instructor/validation/test_bootstrap.jl`
Expected: `root bootstrap | 4 4` and `environment pins | 2 2`.

- [ ] **Step 6: Commit**

```bash
git add .gitignore LICENSE AGENTS.md CLAUDE.md Include.jl Project.toml Manifest.toml code .agents instructor docs
git commit -m "Set up the pinned environment and course package from CHEME 5800"
```

---

### Task 2: Course settings and the weekly bundle builder

**Files:**
- Create: `course.toml`
- Create (copy, then edit): `scripts/build_week.py`, `instructor/validation/test_week_bundles.py`
- Create (copy, unchanged): `scripts/build-week.sh`, `.github/workflows/release-week.yml`,
  `instructor/validation/release_scope.jl`, `instructor/validation/notebook_style_check.py`

**Interfaces:**
- Produces: `course_settings(path: Path = REPOSITORY_ROOT / "course.toml") -> dict` and
  `bundle_name(settings: dict, week: int, patch: int) -> str` in `scripts/build_week.py`; the module
  constants `COURSE = course_settings()` and `COURSE_TITLE = COURSE["title"]`. `docs/make.jl`
  (Task 5) reads the same `course.toml`.

- [ ] **Step 1: Write `course.toml`**

```toml
# Course identity. scripts/build_week.py and docs/make.jl read this file.
number = "5820"
title = "CHEME 5820"
term = "Spring 2027"
repository = "varnerlab/CHEME-5820-CourseRepository-Spring-2027"
```

- [ ] **Step 2: Copy the test file and write the failing tests**

In the copied `test_week_bundles.py`, change the three expected titles from
`"CHEME 4800/5800 - Week 06 (L6a)"`, `"CHEME 4800/5800 - Week 06"`, and `"CHEME 4800/5800 - Week 05"`
to `"CHEME 5820 - Week 06 (L6a)"`, `"CHEME 5820 - Week 06"`, and `"CHEME 5820 - Week 05"`. Add:

```python
    def test_course_settings_name_the_bundle(self):
        settings = builder.course_settings()
        self.assertEqual(settings["title"], "CHEME 5820")
        self.assertEqual(builder.bundle_name(settings, 1, 0), "CHEME-5820-Spring-2027-Week-01.0")

    def test_missing_course_setting_is_an_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "course.toml"
            path.write_text('number = "5820"\ntitle = "CHEME 5820"\n')
            with self.assertRaises(builder.BuildError):
                builder.course_settings(path)

    def test_bundle_readme_names_this_course(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            week = _week_with_meetings(root, "L1b", "L1c", "L1d")
            scope = builder.release_scope({}, week, 1, 0)
            builder.write_bundle_readme(root, 1, "week-01.0", "Clustering", scope)
            text = (root / "README.md").read_text()
            self.assertTrue(text.startswith("# CHEME 5820 Spring 2027: Week 01"))
            self.assertNotIn("5800", text)
            self.assertNotIn("Fall 2026", text)
```

- [ ] **Step 3: Run the tests to see them fail**

Run: `python3 -m unittest discover -s instructor/validation -p 'test_week_bundles.py'`
Expected: FAIL; `ModuleNotFoundError` or `FileNotFoundError` for `scripts/build_week.py`.

- [ ] **Step 4: Copy the scripts and parameterize `scripts/build_week.py`**

Copy the five unchanged files. In `build_week.py`, add `course_settings` (reads the TOML file and
raises `BuildError` naming the first missing key among `number`, `title`, `term`, `repository`)
and `bundle_name` (returns `f"CHEME-{number}-{term with spaces replaced by '-'}-Week-{week:02d}.{patch}"`).
Replace the three hard-coded names: `COURSE_TITLE`, the README heading
(`f"# {COURSE['title']} {COURSE['term']}: Week {week:02d}"`), and the `bundle_name` assignment in
`main()`.

- [ ] **Step 5: Run the tests to see them pass**

Run: `python3 -m unittest discover -s instructor/validation -p 'test_week_bundles.py'`
Expected: `OK`. The manifest-consistency test passes with no weeks yet.

- [ ] **Step 6: Commit**

```bash
git add course.toml scripts .github/workflows/release-week.yml instructor/validation
git commit -m "Read the course name from course.toml in the bundle builder"
```

---

### Task 3: Notebook runner for validation

**Files:**
- Create: `instructor/validation/notebook_runner.jl`
- Test: `instructor/validation/test_notebook_runner.jl`

**Interfaces:**
- Produces: `run_notebook(path::AbstractString; substitutions::Vector{Pair{String,String}} = Pair{String,String}[], preload::Vector{String} = String[])::Module`.
  Every week's `runtests.jl` uses this function to run a notebook's code cells in order. A lab's
  validation passes `preload = [path to src/Compute-solution.jl]`, so that the guard in the lab's
  `Include.jl` skips the student stub, and passes `substitutions = ["session_code = 0" => "session_code = 4821"]`
  for the check-in cell.

- [ ] **Step 1: Write the failing test**

```julia
# instructor/validation/test_notebook_runner.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
include(joinpath(@__DIR__, "notebook_runner.jl"))
using Test
import JSON

"""Write a minimal notebook with one code cell for each source string."""
function write_fixture_notebook(path::AbstractString, sources::Vector{String})
    cells = Any[]
    for (index, source) in enumerate(sources)
        push!(cells, Dict("cell_type" => "code", "id" => "cell-$(index)", "metadata" => Dict(),
            "execution_count" => nothing, "outputs" => Any[], "source" => [source]))
    end
    write(path, JSON.json(Dict("cells" => cells, "metadata" => Dict(), "nbformat" => 4, "nbformat_minor" => 5)))
end

@testset "notebook runner" begin
    folder = mktempdir()
    notebook = joinpath(folder, "fixture.ipynb")
    write_fixture_notebook(notebook, ["total = 0", "for i in 1:3\n    total += i\nend",
        "flag = false", "here = @__DIR__"])

    workspace = run_notebook(notebook; substitutions = ["flag = false" => "flag = true"])
    @test workspace.total == 6 # Jupyter's soft scope lets the loop update the global
    @test workspace.flag == true
    @test normpath(workspace.here) == normpath(folder) # so a cell's include(joinpath(@__DIR__, "Include.jl")) works

    # A substitution that matches no cell is an error, so a renamed variable cannot skip it silently.
    @test_throws ArgumentError run_notebook(notebook; substitutions = ["missing = 1" => "missing = 2"])

    stub = joinpath(folder, "Preloaded.jl")
    write(stub, "module Preloaded\nconst VALUE = 42\nend\n")
    @test run_notebook(notebook; preload = [stub]).Preloaded.VALUE == 42
end
```

- [ ] **Step 2: Run the test to see it fail**

Run: `julia --startup-file=no --project=. instructor/validation/test_notebook_runner.jl`
Expected: FAIL, `SystemError` opening `notebook_runner.jl`.

- [ ] **Step 3: Implement `run_notebook` in `instructor/validation/notebook_runner.jl`**

Set `ENV["GKSwstype"] = "100"` so that plots draw without a display. Make a new module, define
`include(path) = Base.include(@__MODULE__, path)` inside it, include each `preload` file into it,
then run each code cell with
`Base.include_string(REPL.softscope, workspace, source, joinpath(dirname(path), "validation-cell-$(index).jl"))`,
the same call the CHEME 5800 `instructor/validation/week-07/runtests.jl` uses. Apply every
substitution to every code cell before running it; throw `ArgumentError` naming any left side that
matches no code cell.

- [ ] **Step 4: Run the test to see it pass**

Run: `julia --startup-file=no --project=. instructor/validation/test_notebook_runner.jl`
Expected: `notebook runner | 5 5`.

- [ ] **Step 5: Commit**

```bash
git add instructor/validation/notebook_runner.jl instructor/validation/test_notebook_runner.jl
git commit -m "Add a shared notebook runner for weekly validation"
```

---

### Task 4: Lab check-in helper, checking script, and Canvas template

**Files:**
- Create: `code/src/CheckIn.jl`
- Modify: `code/src/VLDataScienceMachineLearningPackage.jl` (one `include` after `Indifference.jl`, one `export`)
- Create: `instructor/checkin/check.jl`, `instructor/canvas/CHECK-IN-TEMPLATE.txt`
- Test: `instructor/validation/test_checkin.jl`

**Interfaces:**
- Produces, in the course package: `checkin_case(session_code::Integer, number_of_cases::Integer)::Int`,
  which returns `mod(7919 * session_code, number_of_cases) + 1` and throws `ArgumentError` when
  `session_code` is outside `1000:9999` or `number_of_cases < 1`. The message for a bad code is
  "The session code is the four-digit number on the board, from 1000 to 9999."
- Produces, the contract every lab follows (week plans implement it): each lab has
  `src/CheckIn.jl` with a module `L{n}{x}CheckIn` (for example `L1dCheckIn`) that exports
  `checkin_number(session_code::Integer)::Float64`. The function reads one value from the lab's own
  data at case `checkin_case(session_code, number_of_cases)` and returns it rounded to 3 decimals;
  its docstring names the data file and the column. L1b, which has no data, is the one exception
  (see the weeks 1 to 4 plan). The lab's `Include.jl` includes `src/CheckIn.jl`.
- Produces, in `instructor/checkin/check.jl`:
  `expected_number(repository_root::AbstractString, meeting::AbstractString, session_code::Integer)::Float64`,
  `parse_answer(text)::Union{Float64,Nothing}`, `find_answer_column(table::DataFrame)::String`,
  `check_export(export_path::AbstractString, expected::Float64)::DataFrame` (columns `name`,
  `submitted`, `matches`), and `main(arguments::Vector{String})`.

- [ ] **Step 1: Write the failing test**

```julia
# instructor/validation/test_checkin.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
include(joinpath(@__DIR__, "..", "checkin", "check.jl"))
using Test, CSV, DataFrames

@testset "checkin_case" begin
    @test checkin_case(4821, 10) == 10
    @test checkin_case(4822, 10) == 9
    @test checkin_case(1000, 50) == 1
    @test checkin_case(9999, 37) == 10
    @test all(code -> 1 <= checkin_case(code, 37) <= 37, 1000:9999)
    @test_throws ArgumentError checkin_case(0, 10)     # the placeholder left in the cell
    @test_throws "four-digit number on the board" checkin_case(0, 10)
    @test_throws ArgumentError checkin_case(999, 10)
    @test_throws ArgumentError checkin_case(10000, 10)
    @test_throws ArgumentError checkin_case(4821, 0)
end

@testset "checking a Canvas export" begin
    root = mktempdir()
    meeting = joinpath(root, "weeks", "week-99", "L99b")
    mkpath(meeting)
    write(joinpath(meeting, "Include.jl"), "checkin_number(session_code) = round(session_code / 7; digits = 3)\n")
    @test expected_number(root, "L99b", 4821) == 688.714
    @test_throws ArgumentError expected_number(root, "L98b", 4821)

    @test parse_answer("<p> 688.714 </p>") == 688.714
    @test parse_answer("about 700") === nothing
    @test parse_answer(missing) === nothing

    export_path = joinpath(root, "export.csv")
    CSV.write(export_path, DataFrame(
        "name" => ["Ada", "Ben", "Cy"],
        "id" => [1, 2, 3],
        "123: Check-in number: type the number that the last cell of the lab printed." =>
            ["688.714", "<p>688.7</p>", ""],
        "124: Who did you work with?" => ["Ben", "Ada", "Ada"]))
    result = check_export(export_path, 688.714)
    @test result.name == ["Ada", "Ben", "Cy"]
    @test result.matches == [true, false, false]
    @test_throws ArgumentError find_answer_column(DataFrame("name" => ["Ada"]))
end
```

- [ ] **Step 2: Run the test to see it fail**

Run: `julia --startup-file=no --project=. instructor/validation/test_checkin.jl`
Expected: FAIL, `SystemError` opening `check.jl`.

- [ ] **Step 3: Implement `checkin_case` in `code/src/CheckIn.jl`**

Docstring explains that the multiplier 7919 is prime, so that neighboring session codes pick
cases far apart. Include and export it in `VLDataScienceMachineLearningPackage.jl`, with a comment
in the style of the neighboring lines: `# checkin_case: picks one case of a lab's data from the session code (lab check-ins)`.

- [ ] **Step 4: Implement `instructor/checkin/check.jl`**

- The file starts by including the root `Include.jl` and `using CSV, DataFrames`, so that it runs
  as a script.
- `expected_number`: find exactly one folder `weeks/week-*/<meeting>` under `repository_root`
  (else `ArgumentError` naming the meeting), include its `Include.jl` into `Main`, and call
  `checkin_number` through `Base.invokelatest`, because the function is defined after the caller
  was compiled.
- `parse_answer`: `missing` gives `nothing`; otherwise remove HTML tags with `r"<[^>]*>"`, strip
  spaces, and return `tryparse(Float64, ...)`.
- `find_answer_column`: the one column whose lowercase name contains `"check-in number"`; zero or
  several give `ArgumentError`.
- `check_export`: reads the CSV with every column as `String`; `matches` is true when the parsed
  answer is within `0.0005` of `expected`.
- `main`: usage `julia --startup-file=no --project=. instructor/checkin/check.jl <meeting> <session code> <Canvas export .csv>`;
  writes `<export name>-checked.csv` next to the export, never inside the repository, and prints
  `L1d: 23 of 25 check-in numbers match 0.437.` The file ends with
  `if abspath(PROGRAM_FILE) == @__FILE__ main(ARGS) end`.

- [ ] **Step 5: Write `instructor/canvas/CHECK-IN-TEMPLATE.txt`, word for word**

```text
INSTRUCTOR-FACING CANVAS COPY: lab check-in template

Copy this file to instructor/canvas/L{n}{x}-check-in.txt for each lab, and fill in the
three discussion activities from the lab notebook. Canvas does not import this file, so
enter the check-in by hand:

1. In Canvas, go to Quizzes > + Quiz (Classic Quizzes). Set Quiz Type to "Graded Survey"
   with 1 point, so that a student receives full credit for submitting.
2. Copy the title and the student instructions below into the quiz details.
3. Under Options, check "Require an access code" and type the session code: a number
   from 1000 to 9999 that you choose for this lab session. Do not write the code in
   this file or anywhere else in the repository.
4. Set "Available from" to the start of the lab session and "Until" to its end.
5. Add the five questions below as Essay questions.
6. Publish the check-in and add it to the week's module.

After the session, download the Student Analysis report from Quiz Statistics and run
julia --startup-file=no --project=. instructor/checkin/check.jl L{n}{x} <session code> <report .csv>

Title:
L{n}{x} Lab Check-in: {lab title}

Student instructions:
Type the session code on the board to open this check-in. Answer the three discussion
activities from today's lab, name your partner, and type the check-in number that the
last cell of the lab printed. You receive full credit for submitting this check-in.

Questions:
1. Predict: {the question of the lab's first discussion activity}
2. Check: {the question of the lab's second discussion activity}
3. Explain: {the question of the lab's third discussion activity}
4. Who did you work with?
5. Check-in number: type the number that the last cell of the lab printed.
```

- [ ] **Step 6: Run the test to see it pass**

Run: `julia --startup-file=no --project=. instructor/validation/test_checkin.jl`
Expected: `checkin_case | 10 10` and `checking a Canvas export | 8 8`.

- [ ] **Step 7: Commit**

```bash
git add code/src/CheckIn.jl code/src/VLDataScienceMachineLearningPackage.jl instructor/checkin instructor/canvas instructor/validation/test_checkin.jl
git commit -m "Add the lab check-in helper, checking script, and Canvas template"
```

---

### Task 5: Package documentation site

**Files:**
- Create (copy, unchanged): `docs/Project.toml`, `docs/src/library.md`, `.github/workflows/documentation.yml`
- Create (copy, then edit): `docs/make.jl`, `docs/src/index.md`

**Interfaces:**
- Consumes: `course.toml` (Task 2), `checkin_case` docstring (Task 4).

- [ ] **Step 1: Edit `docs/make.jl`**

Read `course.toml` with `TOML.parsefile(joinpath(@__DIR__, "..", "course.toml"))`. Set
`sitename = "$(title) - $(term)"`, `canonical = "https://varnerlab.github.io/CHEME-5820-CourseRepository-Spring-2027"`
built from `repository`, and `deploydocs(repo = "github.com/$(repository).git", ...)`.

- [ ] **Step 2: Rewrite `docs/src/index.md`**

Keep the CHEME 5800 page's three sections ("Using the library", "Where things live", "Deeper
dives"). The heading is `# CHEME 5820 Spring 2027`, followed by the full course name. Cut the CHEME
5800 examples (the simplex method, linear programming) and name no topic that the course package
does not hold yet. This file ships in every student bundle.

- [ ] **Step 3: Build the site locally**

Run: `julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()' && julia --startup-file=no --project=docs docs/make.jl`
Expected: `docs/build/index.html` exists and contains `CHEME 5820 - Spring 2027`; the
`checkin_case` docstring appears in `docs/build/library/index.html`. The deploy step reports that it
is skipping, because it runs only on GitHub. Deploying from a private repository needs GitHub
Pages enabled for it; that is the instructor's decision at the first push.

- [ ] **Step 4: Commit**

```bash
git add docs/make.jl docs/Project.toml docs/src .github/workflows/documentation.yml
git commit -m "Add the course package documentation site"
```

---

### Task 6: Week 0 onboarding and the root README

**Files:**
- Create: `weeks/week-00/release.toml`, `instructor/validation/week-00/runtests.jl`
- Create (copy from the CHEME 5800 `weeks/week-00/W0a/`, then edit): `weeks/week-00/W0a/Include.jl`,
  `weeks/week-00/W0a/src/HelloWorld.jl`, `weeks/week-00/W0a/CHEME-5820-W0a-Onboarding-SystemCheck-Spring-2027.ipynb`
- Create (adapt from the CHEME 5800 file): `weeks/week-00/README.md`, `README.md`

**Interfaces:**
- Consumes: `COURSE_*` constants (Task 1), `run_notebook` (Task 3).
- Produces: the meeting `Include.jl` pattern for later weeks: the constant `W0A_ROOT` (in general
  `L{n}{X}_ROOT`, for example `L1D_ROOT`), the guard on `COURSE_BOOTSTRAP_LOADED` and
  `COURSE_PROJECT`, and the three sections PATHS, CODE, IMPORTS of the CHEME 5800 meeting files.

- [ ] **Step 1: Write `weeks/week-00/release.toml`**

```toml
schema_version = 2
week = 0
version = "1.0"
status = "ready"
title = "Course setup and system check"

languages = ["Julia"]
entry_notebooks = [
  "W0a/CHEME-5820-W0a-Onboarding-SystemCheck-Spring-2027.ipynb",
]
supporting_notebooks = []
datasets = []
student_paths = ["README.md", "release.toml", "W0a"]
instructor_only_paths = [
  "../../instructor/validation/week-00",
]

[validation]
julia = "julia --startup-file=no --project=. instructor/validation/week-00/runtests.jl"
external_packages_required = true
network_required = false
```

- [ ] **Step 2: Write the failing test**

```julia
# instructor/validation/week-00/runtests.jl
include(joinpath(@__DIR__, "..", "notebook_runner.jl"))
using Test

const WEEK00 = normpath(joinpath(@__DIR__, "..", "..", "..", "weeks", "week-00"))
const W0A_NOTEBOOK = joinpath(WEEK00, "W0a", "CHEME-5820-W0a-Onboarding-SystemCheck-Spring-2027.ipynb")

@testset "W0a system check runs end to end" begin
    workspace = run_notebook(W0A_NOTEBOOK;
        substitutions = ["do_you_see_the_histogram = false" => "do_you_see_the_histogram = true"])
    @test workspace.message_that_we_get == "Hello World!"
    @test length(workspace.samples) == 10_000
end

@testset "week 0 names this course" begin
    for path in (W0A_NOTEBOOK, joinpath(WEEK00, "README.md"), joinpath(WEEK00, "W0a", "Include.jl"))
        text = read(path, String)
        @test !occursin("5800", text)
        @test !occursin("Fall 2026", text)
    end
    @test occursin("CHEME 5820", read(W0A_NOTEBOOK, String))
end
```

- [ ] **Step 3: Run the test to see it fail**

Run: `julia --startup-file=no --project=. instructor/validation/week-00/runtests.jl`
Expected: FAIL, the W0a notebook does not exist.

- [ ] **Step 4: Copy and adapt W0a**

Copy the three W0a files. Rename the course, the term, and the constants (`CHEME5800_W0A_ROOT`
→ `W0A_ROOT`, the bootstrap constants as in Task 1). Change "before L1a" to "before L1b", the
first meeting of CHEME 5820. Keep the two tasks and the system-check tests. Clear all outputs.
Leave out W0b: its ideal-gas calculation previews CHEME 5800 week 2 material.

- [ ] **Step 5: Adapt `weeks/week-00/README.md` and the root `README.md`**

- Week 0 README: the CHEME 5800 file with W0b removed, the course name changed, and one added
  sentence for students who took CHEME 5800: "If you completed the CHEME 5800 system check, run
  this one too, because CHEME 5820 has its own course environment."
- Root README: the CHEME 5800 sections, in the same order, with this course's name, the bundle name
  `CHEME-5820-Spring-2027-Week-XX.Y.zip`, release one class meeting at a time from week 5 on, and
  no week 13 exception. The "Weekly materials" table lists the 16 weeks with the topics of Section
  5.1 of the design. Add a section "Lab check-ins" with three sentences: each lab ends with a
  Canvas check-in; the check-in opens with the session code written on the board during the lab;
  you receive credit for submitting it during the session.

- [ ] **Step 6: Run the test to see it pass**

Run: `julia --startup-file=no --project=. instructor/validation/week-00/runtests.jl`
Expected: `W0a system check runs end to end | 2 2` and `week 0 names this course | 7 7`, with the
notebook's own system-check tests passing inside the run.

- [ ] **Step 7: Check notebook style and read the student text**

Run: `python3 instructor/validation/notebook_style_check.py weeks/week-00/W0a/*.ipynb --strict`
Expected: no findings. Then read both READMEs and every markdown cell of W0a in full against the
writing rules in Global Constraints, and fix what fails.

- [ ] **Step 8: Commit**

```bash
git add README.md weeks/week-00 instructor/validation/week-00
git commit -m "Add the week 0 system check and the root README"
```

---

### Task 7: Release check of week 0, from a fresh clone

**Files:** none created; this task checks the committed tree.

- [ ] **Step 1: Run every check on the committed tree**

Run, from the repository root:
```bash
julia --startup-file=no instructor/validation/test_bootstrap.jl
julia --startup-file=no --project=. instructor/validation/test_notebook_runner.jl
julia --startup-file=no --project=. instructor/validation/test_checkin.jl
julia --startup-file=no --project=. instructor/validation/week-00/runtests.jl
python3 -m unittest discover -s instructor/validation -p 'test_week_bundles.py'
```
Expected: every suite passes.

- [ ] **Step 2: Build the week 0 bundle and test it extracted**

Run: `python3 scripts/build_week.py 0 --expected-tag week-00.0`
Expected: `dist/CHEME-5820-Spring-2027-Week-00.0.zip`. Extract it to a temporary folder whose name
contains a space, then run `julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'`
and `julia --startup-file=no --project=. -e 'include("weeks/week-00/W0a/Include.jl"); println("SETUP-OK")'`
inside it. Expected: `SETUP-OK`. Then run `grep -rl "5800\|Fall 2026" .` inside the extracted
bundle. Expected: no file outside `code/`. List any match inside `code/` for the instructor: the
vendored package keeps its CHEME 5800 comments.

- [ ] **Step 3: Repeat from a fresh clone, as on the teaching laptop**

Run: `git clone "$(pwd)" "$(mktemp -d)/clone"`, then in the clone run Step 1's five commands.
Expected: every suite passes, which shows that nothing the course needs is git-ignored or left on
this computer.

- [ ] **Step 4: Report to the instructor**

List every file a student receives in the week 0 bundle (from the bundle's inventory file), state
which ones were read in full, and report the check results. Do not push, and do not tag. Ask
whether to push `main` to GitHub, which the teaching laptop needs before it can `git pull`.
