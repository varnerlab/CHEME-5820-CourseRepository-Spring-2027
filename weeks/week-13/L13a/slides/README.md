# L13a lecture slides

[PDF deck](CHEME-5820-L13a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L13a-Slides-Spring-2027.tex)

The 25-slide deck follows the
[Transformers as Stacked Modern Hopfield Retrieval lecture](../CHEME-5820-L13a-Lecture-Transformers-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L13a/` in the repository.
The `make figures` command converts the lecture figure `figs/Fig-Transformer-Block.svg` to a PDF in
`assets/`, which needs `rsvg-convert`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the examples |
| 4–6 | Attention as Retrieval |
| 7–9 | Self-Attention: the projections, the boxed result, and the scale factor |
| 10–11 | Multiple Heads, and Order and Position |
| 12 | Example: Self-Attention for Sentiment Classification |
| 13–18 | The Transformer Block |
| 19–23 | The GPT-Style Decoder |
| 24 | Example: NanoGPT on Tiny Shakespeare |
| 25 | Summary |

The LaTeX source has a note on slides 2–25 that names the lecture or example passages that the slide covers. The
notes do not appear in the PDF. Slides 16 and 17 show the lower and the upper part of the lecture's
transformer block figure, which is too tall for one slide. These slides come after the slides on layer
normalization and the feedforward network, which define the symbols in the figure.

Slides 9 and 11 use the derivation notebook. The permutation matrix has its own symbol on slide 11,
because the lecture uses the derivation notebook's symbol for the position vectors. The counts on slide 12
and the text on slide 24 come from a run of the example notebooks on December 22, 2026, with Julia 1.13.5.
The counts on slide 12 come from one training run and can change with the Julia version. The lecture has no
Lab section, so the deck has no Lab slide.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L13a-Lecture-Transformers-Spring-2027.ipynb | `46f672e5b6fa476c8d9cee7062e1e50a0c013c8d6eb0d7aacf556de9e793b2c1` |
| CHEME-5820-L13a-Example-AttentionSentiment-Spring-2027.ipynb | `d7c56efe63838140f525cc6a4fcbb67dcda6e77eebacabef49d3248d5401aaa1` |
| CHEME-5820-L13a-Example-NanoGPTShakespeare-Spring-2027.ipynb | `6ff548961d08904d75501d9385e0ebfa9bb5d53e1465acbc403de1bedc34a7c6` |
| CHEME-5820-L13a-Derivation-Attention-Spring-2027.ipynb | `a7bfa14da085dc3de44235a997e68bbb4e6caaa2946a1b73c16cab00bd7ee8db` |
