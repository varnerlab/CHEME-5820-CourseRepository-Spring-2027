# L4c lecture slides

[PDF deck](CHEME-5820-L4c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L4c-Slides-Spring-2027.tex)

The 20-slide deck follows the
[Kernel Functions and Kernel Regression lecture](../CHEME-5820-L4c-Lecture-KernelFunctions-Spring-2027.ipynb)
section by section.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L4c/` in the repository.
The `make figures` command copies the figure PDF from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–4 | Title, learning objectives, the example, and the opening on the covariance matrix |
| 5–7 | Kernel Functions |
| 8–9 | Can any function be a kernel function? |
| 10 | The firm similarity example, with results from Tasks 1–2 of the companion example |
| 11–14 | Kernel regression and the dual form of ridge regression |
| 15–17 | Kernel ridge regression |
| 18 | The Kernel Trick |
| 19 | Lab |
| 20 | Summary |

The LaTeX source has a note on slides 2–20 that names the lecture passages that the slide covers. The
notes do not appear in the PDF. The deck shows the prediction formula (slide 15) before the regression figure (slide 16). The lecture shows the figure first. The lecture also opens with the covariance matrix, before its learning objectives; the deck shows it on slide 4.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L4c-Lecture-KernelFunctions-Spring-2027.ipynb | `39b69b07183ad30c72a8db4712d72bfdf6b3f78ad6c4ea7c96443c2a868bc112` |
| CHEME-5820-L4c-Example-FirmSimilarityScores-Spring-2027.ipynb | `aa5fe6b89f70062ddd62277f49cfe48cf31fda6432fb7d6e3e26cbc10afe03b4` |
| CHEME-5820-L4c-Derivation-CovarianceRedux-Spring-2027.ipynb | `126221efdddb6f95cd801224b7d09858943b83922b4e5b81b7025956f7757952` |
| CHEME-5820-L4c-Advanced-MercerTheorem-Spring-2027.ipynb | `0d5db37795bcd2f1aad906ab29570a992d309ed5373542e7d426b3584c064a27` |
