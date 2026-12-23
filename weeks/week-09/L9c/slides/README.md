# L9c lecture slides

[PDF deck](CHEME-5820-L9c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L9c-Slides-Spring-2027.tex)

The 25-slide deck follows the
[Skip-Gram, Negative Sampling, and GloVe lecture](../CHEME-5820-L9c-Lecture-SkipGramAndGloVe-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L9c/` in the repository.
The `make figures` command converts the three SVG figures in the lecture's `figs` folder to light PDF
files in `assets/`, and needs `rsvg-convert`. Slide 15 shows the pipeline figure in two rows, and slide 17
crops the context window figure to the window.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the examples |
| 4–8 | Skip-Gram Model |
| 9–13 | Negative Sampling as a Contrastive Objective |
| 14 | The Skip-Gram example |
| 15–22 | GloVe, with the GloVe example |
| 23 | Practical Considerations |
| 24 | Lab |
| 25 | Summary |

The LaTeX source has a note on slides 2–25 that names the lecture or example passages that the slide covers. The
notes do not appear in the PDF. The connection to
pointwise mutual information on slide 13 is written for one pair of words, where the lecture writes it for the two
weight matrices. Slide 13 also gives the noise distribution for which the connection holds.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L9c-Lecture-SkipGramAndGloVe-Spring-2027.ipynb | `7e4978922b1efdf1eca359be635a22131dfbbfc4bac92defc07ea792b87e3d63` |
| CHEME-5820-L9c-Example-SkipGram-Spring-2027.ipynb | `7497c439d3c9404dd9e40d960acbd0d36ad4c7c0c6706037e4446af937abf3fc` |
| CHEME-5820-L9c-Example-GloVe-Spring-2027.ipynb | `40fa3f732d1b56653c4dc5ab45a437f66230d8b87c503490629dde5b72a2bef5` |
| CHEME-5820-L9d-Lab-SkipGram-Spring-2027.ipynb | `9f45936a72cb59d164b9d2baf4186b66a99372bb3baae99d5fe339b2def55bc4` |
