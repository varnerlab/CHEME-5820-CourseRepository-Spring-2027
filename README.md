# CHEME 5820: Machine Learning and Artificial Intelligence Methods for Engineers (Spring 2027)

This course develops the machine learning and artificial intelligence methods that engineers use
to find structure in data, make calibrated decisions, generate new samples, and predict and plan
the behavior of engineered systems. Using Julia, we work through clustering, classification, kernel methods,
energy-based and generative models, word embeddings, recurrent networks, transformers, state space
models, self-supervised learning, and graph neural networks. The course ends by planning a feed
schedule for a fed-batch bioreactor with a learned world model.

## Getting the course material

There are two ways to use the course materials:

1. **Download the weekly bundle (recommended; no Git required).** On the
   [Releases page](https://github.com/varnerlab/CHEME-5820-CourseRepository-Spring-2027/releases),
   open the release for the week, expand **Assets**, and download the file named
   `CHEME-5820-Spring-2027-Week-XX.Y.zip`. Do not download either automatically
   generated **Source code** archive. Published bundles are versioned snapshots;
   corrections are issued as new releases rather than silently replacing files.
   Starting with week 5, a week's materials are released one class meeting at a
   time, and the last number in the release name tells you how many meetings it
   contains: `.0` is the first meeting only, `.1` the first two, and so on. Every
   release contains everything in the earlier ones, so always download the most
   recent release for the week. Corrections ship with the next release.
2. **Clone the repository (for Git users).** The complete authoring repository is
   available at
   [varnerlab/CHEME-5820-CourseRepository-Spring-2027](https://github.com/varnerlab/CHEME-5820-CourseRepository-Spring-2027).
   Current instructional materials are organized under [`weeks/`](weeks/).

Problem sets and the practicum are distributed through separate repositories; see
[Assignments and practicum](#assignments-and-practicum).

In the labs where you write code, the weekly bundle includes the reference solution
`src/Compute-solution.jl` beside the student file `src/Compute.jl`. The notebooks load
the student file by default. You can compare your work with the included solution
without visiting the main repository.

## One-time setup

The course materials run with Julia 1.12 and later versions, in VS Code with the
Julia and Jupyter extensions. The complete installation guide, system check, and
troubleshooting table are in the [Week 0 onboarding guide](weeks/week-00/README.md).

In brief:

1. Install the current release of Julia with
   [`juliaup`](https://github.com/JuliaLang/juliaup).
2. Install [VS Code](https://code.visualstudio.com/download). Open its Extensions
   view (`Ctrl+Shift+X` on Windows/Linux or `Cmd+Shift+X` on macOS), then find and
   install both official extensions in this table. Reload VS Code if it asks you to.

   | Search for | Publisher | Extension identifier |
   |---|---|---|
   | [Julia](https://marketplace.visualstudio.com/items?itemName=julialang.language-julia) | julialang | `julialang.language-julia` |
   | [Jupyter](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) | Microsoft | `ms-toolsai.jupyter` |

3. From the repository root or an extracted bundle root—the directory containing
   `Project.toml`—run the setup file:

   ```bash
   julia Setup.jl
   ```

   The setup file installs the course packages and adds a notebook kernel named **Julia**.
   It prints `SETUP-OK` when it finishes. Run it again after you update Julia.

4. Open and complete the
   [Week 0 system-check notebook](weeks/week-00/W0a/CHEME-5820-W0a-Onboarding-SystemCheck-Spring-2027.ipynb).
   A green final test means the installation is ready for class.

A GitHub account and [GitHub Desktop](https://desktop.github.com) are needed for
problem sets, but not for the weekly lecture and lab bundles.

## Opening and running a weekly bundle

Follow this sequence for each new weekly release:

1. **Extract the ZIP completely.** Move the resulting
   `CHEME-5820-Spring-2027-Week-XX.Y` folder somewhere you can keep and edit it,
   such as `Documents/CHEME-5820`. Do not open or run files from inside the ZIP.
2. **Open the bundle, not an individual file.** In VS Code, choose
   **File > Open Folder** and select the extracted top-level folder. The correct
   folder contains `Project.toml`, `Manifest.toml`, `README.md`, and `weeks/`.
   Accept the Workspace Trust prompt for this course folder if VS Code displays it.
3. **Prepare this copy of the bundle.** Choose **Terminal > New Terminal** in VS
   Code. Its prompt should be at the bundle root. Run `julia Setup.jl`; `SETUP-OK`
   confirms that the environment is ready. The first setup on a machine may spend
   several minutes downloading and precompiling packages. Let it finish—later starts
   are much faster.
4. **Open the notebook.** In the Explorer sidebar, expand `weeks`, the current
   `week-XX` folder, and the meeting folder (`L1b`, `L1c`, and so on). Open the
   `.ipynb` file listed in that week's `README.md`.
5. **Select Julia and run from the top.** Click **Select Kernel** in the notebook's
   upper-right corner and choose **Julia**. If the list also shows kernels with a
   version number, such as **Julia 1.13**, choose the one without a number, because
   it keeps working after a Julia update. Run the first code cell, which loads the
   meeting's `Include.jl`, and then execute the remaining cells in order with the
   cell run button or `Shift+Enter`.

Messages about downloading or precompiling packages are normal on the first run.
A tan or yellow informational notice is not a failure by itself; investigate only
if a notebook cell reports an error or a course test fails. If **Julia** is
missing from the kernel picker, confirm that both extensions are enabled, run
`julia Setup.jl` again, and restart VS Code. The full troubleshooting table is in the
[Week 0 onboarding guide](weeks/week-00/README.md#troubleshooting).

## Weekly materials

Each weekly guide gives the learning objectives, class-meeting sequence, required
data, and validation instructions for that unit. The links in this table point to
the current source materials; use the [Releases page](https://github.com/varnerlab/CHEME-5820-CourseRepository-Spring-2027/releases)
for published student bundles.

| Week | Topic | Materials |
|---:|---|---|
| 0 | Course setup and system check | [Week 0](weeks/week-00/) |
| 1 | Course introduction and K-means clustering | [Week 1](weeks/week-01/) |
| 2 | Spectral clustering and linear discriminant analysis | [Week 2](weeks/week-02/) |
| 3 | Softmax regression and calibrated decisions | [Week 3](weeks/week-03/) |
| 4 | February break, then kernel methods | [Week 4](weeks/week-04/) |
| 5 | K-nearest neighbors and classical Hopfield networks | [Week 5](weeks/week-05/) |
| 6 | Modern Hopfield networks, attention, and Boltzmann machines | [Week 6](weeks/week-06/) |
| 7 | Restricted Boltzmann machines, Langevin dynamics, and stochastic attention | [Week 7](weeks/week-07/) |
| 8 | Feedforward networks and score-based diffusion | [Week 8](weeks/week-08/) |
| 9 | Word embeddings: bag of words, CBOW, and skip-gram | [Week 9](weeks/week-09/) |
| 10 | Spring break | |
| 11 | Spiking networks and autoencoders | [Week 11](weeks/week-11/) |
| 12 | Recurrent neural networks and long short-term memory networks | [Week 12](weeks/week-12/) |
| 13 | Transformers and structured state space (S4) models | [Week 13](weeks/week-13/) |
| 14 | Contrastive learning and joint-embedding predictive architectures (JEPA) | Posted later in the term |
| 15 | Graph neural networks and a calibrated decision model for bioreactor runs | [Week 15](weeks/week-15/) |
| 16 | Planning with a learned world model | Posted later in the term |

## Lab check-ins

Each lab ends with a check-in on Canvas. The check-in opens with the session code
that is written on the board during the lab. You receive credit for submitting the
check-in during the lab session.

## Course environment and library

The course uses one Julia environment at the repository or extracted-bundle root. The `Project.toml` and `Manifest.toml` files pin the dependencies, including
the semester snapshot of `VLDataScienceMachineLearningPackage` vendored under
[`code/`](code/). No remote course package or Julia registry is needed during
class.

Every notebook loads its meeting-local `Include.jl`, which activates the supplied
root environment and imports the code needed for that meeting. After the one-time
setup, notebooks can be run directly. The
[course library documentation](https://varnerlab.github.io/CHEME-5820-CourseRepository-Spring-2027/)
describes the reusable types and computational routines.

## Assignments and practicum

Problem sets, the practicum, and their solutions are managed in separate
repositories rather than this course-content repository. Assignment links and
release instructions will be distributed through the course communication
channels. GitHub Desktop is the supported way to obtain those repositories without
using Git from a terminal.

Course materials are provided under the [MIT License](LICENSE).
