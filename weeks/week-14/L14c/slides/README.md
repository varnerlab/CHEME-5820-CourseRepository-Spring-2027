# L14c lecture slides

[PDF deck](CHEME-5820-L14c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L14c-Slides-Spring-2027.tex)

The 24-slide deck follows the
[Joint-Embedding Predictive Architectures (JEPA) lecture](../CHEME-5820-L14c-Lecture-JointEmbeddingPrediction-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF
is written to this directory, and the intermediate files go to `build/slides/L14c/` in the
repository. The `make figures` command copies the figure PDF from the lecture's `figs` folder to
`assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4 | Introduction |
| 5–9 | Predict the Embedding, Not the Measurement |
| 10–15 | Prevent Collapse without Negatives |
| 16–18 | Roll the Embedding Forward |
| 19–21 | What Did the JEPA Learn?, with the example |
| 22–23 | Three Ways to Learn without Labels |
| 24 | Summary |

The LaTeX source has a note on slides 2–24 that names the lecture passages that the slide covers.
The notes do not appear in the PDF. Slides 19–21 also use results from the example notebook.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L14c-Lecture-JointEmbeddingPrediction-Spring-2027.ipynb | `01ad1d5b8320b7481ffe99bc9dacaefe995598a665d967a7a7adb0166a19f40d` |
| CHEME-5820-L14c-Example-HeatedTankJEPA-Spring-2027.ipynb | `487b9316a993e91b0b968e2481c26e23c263b5be2639f5ccac681cf7d0b2dbfd` |
