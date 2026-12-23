# L5a lecture slides

[PDF deck](CHEME-5820-L5a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L5a-Slides-Spring-2027.tex)

The 17-slide deck follows the
[K-Nearest Neighbors Approach for Classification lecture](../CHEME-5820-L5a-Lecture-KNNClassification-Spring-2027.ipynb)
section by section.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L5a/` in the repository.
The `make figures` command copies the figure PDFs from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–6 | K-Nearest Neighbor Classification |
| 7–10 | Implementation Considerations |
| 11–15 | Kernelized KNN: From Distance to Similarity |
| 16 | Example, with results from Tasks 1–2 of the companion example |
| 17 | Summary |

The LaTeX source has a note on slides 2–17 that names the lecture passages that the slide covers. The
notes do not appear in the PDF. Slide 15 says that the RBF kernel and the Euclidean distance select the same neighbors. The lecture does not say this. The RBF kernel falls as the Euclidean distance grows, so the two rank the neighbors in the same order. With the data of the companion example, 101 neighbors, and the unweighted vote, the two methods agree on all 800 test points. The deck shows the figure of the kernel-weighted vote (slide 14) after the algorithm. The lecture shows the figure first.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L5a-Lecture-KNNClassification-Spring-2027.ipynb | `b5fb2dd2056153a5cab4c01a7727804075cd99d65f37d44ba2d863fea03201ff` |
| CHEME-5820-L5a-Example-KernelizedKNN-Spring-2027.ipynb | `d98ef3884152eb3999ad0dc504afa75779c5c376aeb6209d3ca3af0ef0856788` |
| CHEME-5820-L5a-Advanced-ConcentrationOfDistances-Spring-2027.ipynb | `18060c80e83f603d117cbdf2d0990887c63ff7d1446f07f1a73b88aac80e4f58` |
