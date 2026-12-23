# L12a lecture slides

[PDF deck](CHEME-5820-L12a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L12a-Slides-Spring-2027.tex)

The 20-slide deck follows the
[Introduction to Recurrent Neural Networks lecture](../CHEME-5820-L12a-Lecture-RecurrentNeuralNetworks-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L12a/` in the repository.
The `make figures` command converts the SVG figure in the lecture's `figs` folder to a light PDF
file in `assets/`, and needs `rsvg-convert`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the examples |
| 4–5 | General problem: Modeling a Sequence |
| 6 | The unrolled network figure |
| 7 | What are Recurrent Neural Networks (RNNs)? |
| 8–11 | Elman Network |
| 12–13 | Jordan Network |
| 14–16 | Training challenges with RNNs, with the derivation notebook |
| 17–18 | The two examples |
| 19 | Where do we go from here? |
| 20 | Summary |

The LaTeX source has a note on slides 2–20 that names the lecture or example passages that the slide covers. The
notes do not appear in the PDF. The
statement about peak times on slide 18 comes from three runs of the example code with different initial weights.
The example notebook in the repository has no saved outputs.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L12a-Lecture-RecurrentNeuralNetworks-Spring-2027.ipynb | `0e302ccb560dfd813b4d2150d0922e91d82942964727635ac1c0faa67f3f4111` |
| CHEME-5820-L12a-Example-RNNTimeSeries-Spring-2027.ipynb | `9ab0f66557366ac4dd95e6f6ecf91bf03e3c1f072db5d39fe339b8abb6735493` |
| CHEME-5820-L12a-Advanced-CoagulationSimulation-Spring-2027.ipynb | `0539821a783da83e06911aa21c959344b677b7bef2e7f75680c4db6fac0c0a6b` |
| CHEME-5820-L12a-Derivation-BackpropagationThroughTime-Spring-2027.ipynb | `ad50dad9a7e5e112896573e0908dcee1ac6b08312cf4bf38351b76b4d4df67da` |
