# L1c lecture slides

[PDF deck](CHEME-5820-L1c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L1c-Slides-Spring-2027.tex)

The 21-slide deck follows the
[Unsupervised Learning and Clustering Approaches lecture](../CHEME-5820-L1c-Lecture-KMeans-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L1c/` in the repository.
The `make figures` command copies the figure PDF from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–5 | Background: What is unsupervised learning and clustering? |
| 6–13 | K-means clustering (Lloyd's algorithm) |
| 14–16 | What are the limitations of K-means? |
| 17–18 | The silhouette score and the Calinski–Harabasz index, from the example and the two advanced notebooks |
| 19–20 | The companion example |
| 21 | Summary |

The LaTeX source has a note on slides 2–21 that names the lecture or example passages that it covers. The
notes do not appear in the PDF. The lecture gives the
starting strategies inside the algorithm. The deck gives the strategies on slide 12, after the objective
and the convergence argument that the strategies use. The customer groups and the best numbers of clusters on
slide 20 are the output of the example code with its seed. The deck writes the mean of a feature with a
bar, because the lecture uses the same symbol for a feature mean and for a centroid.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L1c-Lecture-KMeans-Spring-2027.ipynb | `207b075771f77d3852a2db37a6a89ef1a3837f6985459c712252006dc4e24053` |
| CHEME-5820-L1c-Example-KMeansCustomerSpending-Spring-2027.ipynb | `b8aa11e932e8ada6dac425e20622e4c81159748be657ab7e5a74cbee4cc0ec5a` |
| CHEME-5820-L1c-Advanced-SilhouetteScore-Spring-2027.ipynb | `ef3524a86c3d4229d21219c965164c2a181d0fdb0000a515b4c088e2d27383bc` |
| CHEME-5820-L1c-Advanced-CHIScore-Spring-2027.ipynb | `9c4fb849155e3acbab21925574aa7567e509aed3f844e4de4c085bee881abfde` |
