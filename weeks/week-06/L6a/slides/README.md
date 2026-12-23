# L6a lecture slides

[PDF deck](CHEME-5820-L6a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L6a-Slides-Spring-2027.tex)

The 18-slide deck follows the
[Modern Hopfield Networks lecture](../CHEME-5820-L6a-Lecture-ModernHopfieldNetworks-Spring-2027.ipynb).

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L6a/` in the repository.
The `make figures` command copies the figure PDF from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–7 | Idea: Modern Hopfield Networks |
| 8–14 | Algorithm: Memory retrieval, with the example |
| 15–16 | Convergence |
| 17 | Lab |
| 18 | Summary |

The LaTeX source has a note on slides 2–18 that names the lecture passages that the slide covers. The
notes do not appear in the PDF.

These slides change the lecture's presentation or use a companion notebook:

- Slide 9 shows a new drawing of the lecture's matrix-vector figure, with the notation of the
  retrieval algorithm. The figure comes after the retrieval map, because the figure uses the
  probabilities. The new figure is in `../figs/Fig-Memory-Mix/`.
- Slide 12 takes the role of the inverse temperature from the example notebook and the Lab section.
- Slides 14 and 17 take the size of the images and the meaning of a memory from the example and the lab.
- Slide 13 matches attention to the retrieval map term by term. The lecture states this link in its
  learning objectives and its summary.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L6b-Lab-HopfieldMarketGenerator-Spring-2027.ipynb | `6631d59c6e0abf13ad5663a89fdc6b1582e790dfd59f689abdf415bf187fa044` |
| CHEME-5820-L6a-Advanced-ConvergenceAttentionProof-Spring-2027.ipynb | `6aea6559d9bdcbc3e7374f0595886550a0eb31b3c5a57da55e714e4b53704c57` |
| CHEME-5820-L6a-Example-ModernHopfieldNetwork-Spring-2027.ipynb | `2d428266e7d6c9249eb9292a9a371c740bb3486ceec1b2e1bc17b322bd1671af` |
| CHEME-5820-L6a-Lecture-ModernHopfieldNetworks-Spring-2027.ipynb | `c2b43adf5c9c26a8deef43e191544432a0fc35e2eec5e171265dcf11738d4534` |
