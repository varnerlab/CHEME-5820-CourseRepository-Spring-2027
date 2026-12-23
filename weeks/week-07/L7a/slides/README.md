# L7a lecture slides

[PDF deck](CHEME-5820-L7a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L7a-Slides-Spring-2027.tex)

The 22-slide deck follows the
[Restricted Boltzmann Machines lecture](../CHEME-5820-L7a-Lecture-RestrictedBoltzmannMachines-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF
is written to this directory, and the intermediate files go to `build/slides/L7a/` in the
repository. The `make figures` command converts the two figures in the lecture's `figs` folder from
SVG to PDF, writes the PDFs to `assets/`, and needs `rsvg-convert`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4 | Review: Boltzmann Machines |
| 5–11 | Theory: Training Boltzmann Machines |
| 12 | The example |
| 13–14 | Restricted Boltzmann Machines (RBMs) |
| 15–16 | Sampling an RBM (Block Gibbs) |
| 17–20 | Contrastive Divergence (CD-k) |
| 21 | Lab |
| 22 | Summary |

The LaTeX source has a note on slides 2–22 that names the lecture passages that the slide covers.
The notes do not appear in the PDF. Slides 18 and 19 use the average state of a hidden unit with the
states -1 and 1, which is twice the probability of the `on` state minus one. The lecture's text uses
the probability itself. The deck writes the number of training patterns with a capital M, because
the lecture also uses the lowercase letter for the number of hidden units. The probabilities on
slide 12 come from the settings of the example. The three steps on slide 21 come from the L7b lab.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L7a-Lecture-RestrictedBoltzmannMachines-Spring-2027.ipynb | `d681dff71b70ff90c16668e8b063c580708ef3477b94ee4965c2326b00e84706` |
| CHEME-5820-L7a-Example-TrainingSmallBoltzmannMachine-Spring-2027.ipynb | `26fe81dce33cdc5c8d7b416efcb10e3e5067e71dfd775c724f46eb01a32dde30` |
| CHEME-5820-L7a-Advanced-TrainingBoltzmannMachines-Spring-2027.ipynb | `07dcdb93e2c405beeccad5f576b65e6fafedced8d9c083423c3004f789282622` |
| CHEME-5820-L7b-Lab-RBMContrastiveDivergence-Spring-2027.ipynb | `a19b1f8eecece7df897bc6c704651e5707f1d51fcef589405e694eae6c68f131` |
