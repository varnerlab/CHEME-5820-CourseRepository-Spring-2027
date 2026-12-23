# L15a lecture slides

[PDF deck](CHEME-5820-L15a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L15a-Slides-Spring-2027.tex)

The 24-slide deck follows the
[Graph Neural Networks lecture](../CHEME-5820-L15a-Lecture-GraphNeuralNetworks-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF
is written to this directory, and the intermediate files go to `build/slides/L15a/` in the
repository. The `make figures` command converts the figure `gnn-schematic.svg` in the lecture's
`figs` folder to a PDF in `assets/`, and needs `rsvg-convert`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–6 | Why Graph Neural Networks, and What is a Graph? |
| 7–17 | Message Passing, GCN, and Two Generalizations |
| 18–21 | Tasks, Applications, and a Comparison to Other Architectures |
| 22–23 | Example |
| 24 | Summary |

The LaTeX source has a note on slides 2–24 that names the lecture passages that the slide covers.
The notes do not appear in the PDF. Three slides add a step that the lecture does not write out: why
a sum over the neighbors does not depend on their order or number (slide 5), which nodes can reach
node 1 of the figure after two layers (slide 10), and the symmetric weight matrix and the corrupted
edges of link prediction (slide 20). Slides 10 and 19 show parts of the lecture figure. The table on
slide 23 comes from the example notebook.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L15a-Lecture-GraphNeuralNetworks-Spring-2027.ipynb | `292c31b2f9c24eaafc182c3fc4fa3ba22460be2ca875a2d70163d28db3ec5e6e` |
| CHEME-5820-L15a-Example-GraphNeuralNetworks-Spring-2027.ipynb | `3d43dcbe7200542edeb9804355b91d889ca4bfe2aaad07912474da1ea93f12dc` |
