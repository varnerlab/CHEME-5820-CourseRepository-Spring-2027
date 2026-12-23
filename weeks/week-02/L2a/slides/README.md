# L2a lecture slides

[PDF deck](CHEME-5820-L2a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L2a-Slides-Spring-2027.tex)

The 24-slide deck follows the
[Spectral Clustering with the Graph Laplacian lecture](../CHEME-5820-L2a-Lecture-SpectralClustering-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L2a/` in the repository.
The `make figures` command copies the four figure PDFs and the PNG of the two rings from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4 | When K-means Fails |
| 5–8 | The Similarity Graph |
| 8–17 | The Graph Laplacian |
| 18–20 | Spectral Clustering |
| 21–22 | Spectral Clustering as a Relaxed Graph Cut |
| 23 | The companion example |
| 24 | Summary |

The LaTeX source has a note on slides 2–24 that names the lecture or example passages that it covers. The
notes do not appear in the PDF. The derivation on slide 10
leaves out the middle step that the lecture shows. Slide 22 writes out the entries of the partition
matrix, which the lecture gives as a product of two matrices.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L2a-Lecture-SpectralClustering-Spring-2027.ipynb | `c0a2813c9bc8e831c9a29377edb07810ffa55b5cedef1518a4a8831ad36d6565` |
| CHEME-5820-L2a-Example-SpectralClusteringCustomers-Spring-2027.ipynb | `710081f2ae7c38d6392d9c50b522cdf77cc06c6b4ce6ce7291c35430daa30548` |
