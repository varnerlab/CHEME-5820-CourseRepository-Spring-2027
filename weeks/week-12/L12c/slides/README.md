# L12c lecture slides

[PDF deck](CHEME-5820-L12c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L12c-Slides-Spring-2027.tex)

The 18-slide deck follows the
[Long Short-Term Memory (LSTM) Networks lecture](../CHEME-5820-L12c-Lecture-LSTM-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L12c/` in the repository.
The `make figures` command converts the lecture figure `figs/lstm_cell.svg` to a PDF in `assets/`, which
needs `rsvg-convert`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–6 | Recap: Training Challenges with RNNs |
| 7–11 | What are Long Short-Term Memory (LSTM) Networks?, and LSTM Network: Mathematical Formulation |
| 12–13 | Parameter count of the LSTM, and the bioreactor example |
| 14–15 | GRU Network: Mathematical Formulation |
| 16–17 | Computational Complexity and Parameter Scaling |
| 18 | Summary |

The LaTeX source has a note on slides 2–18 that names the lecture or example passages that the slide covers. The
notes do not appear in the PDF. Slide 10 writes out a step that the lecture gives in words: the
derivative of the cell state update, and its product over several time steps. The lecture has no Lab
section, so the deck has no Lab slide.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L12c-Lecture-LSTM-Spring-2027.ipynb | `89c8bbc0576506a444fbf4519e6095c22938e249e689c3c82d902fa462ca7a29` |
| CHEME-5820-L12c-Example-LSTMBioreactor-Spring-2027.ipynb | `81639125fdfafe1def35ca4f8633b630914baf965a4edf777fc67f7e4b11011a` |
| CHEME-5820-L12c-Advanced-BioreactorSimulation-Spring-2027.ipynb | `989782e5b78b6c0b77876e496d96e2eedc3d18c09af6a36dc9f99049a6791d3c` |
