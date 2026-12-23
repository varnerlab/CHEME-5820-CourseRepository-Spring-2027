# L6c lecture slides

[PDF deck](CHEME-5820-L6c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L6c-Slides-Spring-2027.tex)

The 20-slide deck follows the
[Introduction to Boltzmann Machines lecture](../CHEME-5820-L6c-Lecture-BoltzmannMachines-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF
is written to this directory, and the intermediate files go to `build/slides/L6c/` in the
repository. The `make figures` command converts the figure in the lecture's `figs` folder from SVG
to PDF, writes the PDF to `assets/`, and needs `rsvg-convert`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–4 | Title, learning objectives, the example, and the introduction |
| 5–7 | Boltzmann Machines |
| 8–11 | Dynamics |
| 12 | Sampling a Boltzmann Machine (Gibbs Sampling) |
| 13–15 | Stationary Distribution |
| 16–17 | Check: Convergence to Stationary Distribution? |
| 18 | The example |
| 19 | Lab |
| 20 | Summary |

The LaTeX source has a note on slides 2–20 that names the lecture passages that the slide covers.
The notes do not appear in the PDF. The Gibbs sampling algorithm on slide 12 updates the nodes one
at a time from the current state, as the `sample(...)` function in the course package does. The
lecture's text computes every input from the state of the previous turn. Slide 11 evaluates the
lecture's probability at one input, and slide 14 reads the signs of the energy terms from the
formula. The two steps on slide 19 come from the L6d lab.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L6c-Lecture-BoltzmannMachines-Spring-2027.ipynb | `2ca8077291b56ccc35454975f7d9d9b7b595a00fc9353e538cd0d5bc4d596712` |
| CHEME-5820-L6c-Example-SmallBoltzmannMachine-Spring-2027.ipynb | `4c1d95d64f4e606a960697a4160d8d96fa0d9cf314a4e8ce585e0a56bd8b6988` |
| CHEME-5820-L6c-Advanced-TrainingBoltzmannMachines-Spring-2027.ipynb | `bf3662bd86f3c036e9a18cefff78c84b4be95b805aa75d1dab2b8e9f87147434` |
| CHEME-5820-L6d-Lab-SmallBoltzmannMachine-Spring-2027.ipynb | `4747e24a485ddfaa0dab28420c58d037830fc4d411a935863e548df12119dad5` |
