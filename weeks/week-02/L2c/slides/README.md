# L2c lecture slides

[PDF deck](CHEME-5820-L2c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L2c-Slides-Spring-2027.tex)

The 23-slide deck follows the
[Linear Discriminant Analysis (LDA) lecture](../CHEME-5820-L2c-Lecture-LinearDiscriminantAnalysis-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L2c/` in the repository.
The `make figures` command copies the figure PDF from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–9 | Scatter Matrices and Fisher's Criterion |
| 10–12 | LDA and Principal Component Analysis |
| 13–14 | Several Classes |
| 15–18 | Computing LDA: The SVD approach |
| 19–20 | SVD-based LDA algorithm |
| 21–22 | The companion example |
| 23 | Summary |

The LaTeX source has a note on slides 2–23 that names the lecture or example passages that it covers. The
notes do not appear in the PDF. Slide 17 writes out the
whitened scatter, which the lecture states without the steps. Slide 18 shortens the substitution that the
lecture shows line by line.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L2c-Lecture-LinearDiscriminantAnalysis-Spring-2027.ipynb | `dca4aea335be9f120845ca1b0e8916fda361334b8d33cc59e603bbcc56b37c48` |
| CHEME-5820-L2c-Example-BanknoteLDA-Spring-2027.ipynb | `7bdba57f9a2bed1870358678efc9e723b206919d189f1b90d45149acb27e5e4e` |
