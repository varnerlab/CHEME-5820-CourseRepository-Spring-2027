# L11c lecture slides

[PDF deck](CHEME-5820-L11c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L11c-Slides-Spring-2027.tex)

The 20-slide deck follows the
[Autoencoders lecture](../CHEME-5820-L11c-Lecture-Autoencoders-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L11c/` in the repository.
The `make figures` command converts the SVG figure in the lecture's `figs` folder to a light PDF
file in `assets/`, and needs `rsvg-convert`. Slide 4 crops the labels below the network, because two of them
overlap in the figure.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–7 | Autoencoder Architecture |
| 8–9 | Linear Autoencoders and PCA |
| 10–11 | Nonlinear Autoencoders |
| 12–15 | Regularized Autoencoders |
| 16–17 | Autoencoders as Embedding Methods |
| 18 | The example |
| 19 | Lab |
| 20 | Summary |

The LaTeX source has a note on slides 2–20 that names the lecture or example passages that the slide covers. The
notes do not appear in the PDF. The two
errors on slide 18 were computed after one run of the example code, from the reconstructions of all 10,000
images. The example notebook does not report these two errors, and has no saved outputs in the repository.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L11c-Lecture-Autoencoders-Spring-2027.ipynb | `a3fa5ba000615732506c5e0dd6a813852825500fc7f5691fadcb214f2986f321` |
| CHEME-5820-L11c-Example-AutoencoderDigits-Spring-2027.ipynb | `75f08eb46d650eb8db7da9b90c96571d45bb80840f16d486bbee44f70497d4ff` |
| CHEME-5820-L11c-Advanced-Adam-Spring-2027.ipynb | `5237a69da3094947d9fa1935c1e9c08aa941805bec5b2ad64fd42af9ccf31e3d` |
| CHEME-5820-L11d-Lab-FaceAutoencoder-Spring-2027.ipynb | `92691812330d6ecc3e0425492fae688c4f41f96ecff80f8a7016d27e82a8a3f7` |
