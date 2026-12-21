# Week 0 — Course setup and system check

Week 0 is the asynchronous onboarding unit for CHEME 5820. Complete the
required system check before the first scheduled class meeting. Week 0 separates
installation work from Week 1 instruction and remains useful as a diagnostic
baseline throughout the semester. If you completed a system check in another
course, run this one too, because CHEME 5820 has its own course environment.

## Onboarding objectives

By the end of Week 0, students should be able to:

1. verify that Julia 1.12 or a later version is available from a terminal;
2. install the course packages with the setup file;
3. open a course notebook with the `Julia` kernel;
4. load both installed packages and meeting-local source code; and
5. run computation, plotting, and tests from beginning to end.

## Onboarding sequence

| Unit | Status | Purpose | Notebook |
|---|---|---|---|
| W0a | **Required before L1b** | Installation verification and end-to-end smoke test | [Course setup and system check](W0a/CHEME-5820-W0a-Onboarding-SystemCheck-Spring-2027.ipynb) |

## Required setup

Setup has four pieces: Julia, VS Code and two extensions, the course environment,
and the W0a notebook. Budget about half an hour the first time, most of it spent
waiting on downloads.

### 1. Install Julia

Use [`juliaup`](https://github.com/JuliaLang/juliaup), the official Julia installer
and version manager. It is the supported path on both platforms.

**Windows** (PowerShell or Command Prompt):

```powershell
winget install -e --id Julia.Juliaup
```

**macOS** (Terminal; the installer picks the right build for Apple Silicon or Intel):

```bash
curl -fsSL https://install.julialang.org | sh
```

Close and reopen the terminal so it picks up the new path, then check the version:

```bash
julia --version
```

The course materials run with Julia 1.12 and later versions. If the command reports an older
version, select the current release and check again:

```bash
juliaup add release
juliaup default release
```

Direct installers are available from
[julialang.org/downloads](https://julialang.org/downloads/) if `juliaup` will not run
on your machine, but then keeping `julia` on your path is your responsibility.

### 2. Install VS Code and its two extensions

Download VS Code from
[code.visualstudio.com/download](https://code.visualstudio.com/download); the page
offers the Windows and macOS builds. Then install both extensions, either from the
Extensions view (`Ctrl+Shift+X`, or `Cmd+Shift+X` on macOS) or from a terminal:

```bash
code --install-extension julialang.language-julia
code --install-extension ms-toolsai.jupyter
```

| Extension | Identifier | Why the course needs it |
|---|---|---|
| [Julia](https://marketplace.visualstudio.com/items?itemName=julialang.language-julia) | `julialang.language-julia` | Julia language support and the integrated REPL |
| [Jupyter](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) | `ms-toolsai.jupyter` | Opens `.ipynb` files and connects them to the Julia kernel |

### 3. Run the setup file

Download and extract the course bundle, then open a terminal in its top-level
directory, the one holding `Project.toml`. Students do not need Git to download
the weekly bundles. Problem sets are released as separate repositories and do need a
GitHub account and GitHub Desktop, but nothing in Week 0 or in the weekly lectures
and labs requires them.

```bash
julia Setup.jl
```

The command takes several minutes on a new machine, because it downloads and compiles every
package that the course uses. It also adds a notebook kernel named `Julia`, so there is no
separate kernel installation step. It prints `SETUP-OK` when it finishes.

Run `julia Setup.jl` again after you update Julia, so that the packages are compiled for the new
version.

### 4. Run the W0a notebook

Open the extracted bundle folder in VS Code (`File > Open Folder`), then open
[the W0a notebook](W0a/CHEME-5820-W0a-Onboarding-SystemCheck-Spring-2027.ipynb). Choose
the kernel named `Julia` from the kernel picker in the upper right, then run
every cell in order. If the picker also shows kernels with a version number, such as
`Julia 1.13`, choose the one without a number, because it keeps working after a Julia
update.

When the terminal histogram is visible, change `do_you_see_the_histogram` from `false` to
`true` and rerun the final system-check tests.

A completely green W0a test cell is the definition of setup completion.

### If you would rather use Jupyter Lab

VS Code is the supported front end and the one office hours assumes. If you prefer
the browser, `IJulia` will start a server for you from the bundle root:

```bash
julia --project=. -e 'using IJulia; jupyterlab(dir=pwd())'
```

The first run offers to install a private Jupyter through `Conda.jl` if you do not
already have one. The course material behaves identically either way; only the
Troubleshooting table assumes VS Code.

## Troubleshooting

| Symptom | Check |
|---|---|
| `julia` is not found | Close and reopen the terminal so it picks up the new path. On Windows, confirm the Microsoft Store installation finished; on macOS, confirm that `~/.juliaup/bin` is on your path. |
| Julia reports a version older than 1.12 | Run `juliaup add release` and `juliaup default release`, then reopen the terminal and check `julia --version` again. |
| `julia Setup.jl` fails | Confirm that the terminal is at the extracted bundle root containing `Project.toml` and `Manifest.toml`, then retry with a working network connection. |
| The kernel picker offers no `Julia` entry | Step 3 adds that kernel. Rerun Step 3, then restart VS Code. |
| The kernel does not start after a Julia update | The packages may not be compiled for the new version yet. Rerun Step 3, then restart the kernel. |
| The notebook opens but has no run buttons | The Jupyter extension (`ms-toolsai.jupyter`) is not installed. Install it, then reopen the file. |
| The first notebook cell cannot find `Include.jl` | Open the notebook from inside the extracted course bundle without moving it away from its `W0a` folder. |
| The first cell stops with `Setup resolved the wrong Include.jl` | Keep the notebook in its original meeting folder inside the extracted bundle. Open the bundle's top-level folder—the one containing `Project.toml`—in VS Code, restart the kernel, and run from the top. |
| Only the histogram-flag test fails | Confirm that the histogram rendered, set `do_you_see_the_histogram` to `true`, and rerun the test cell. |

If W0a worked previously, rerunning W0a is the fastest way to distinguish an
environment failure from a bug in later course work.

## Instructor validation

From the authoring-repository root:

```bash
julia --startup-file=no --project=. instructor/validation/week-00/runtests.jl
```
