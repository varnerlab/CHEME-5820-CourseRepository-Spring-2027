# L14a lecture slides

[PDF deck](CHEME-5820-L14a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L14a-Slides-Spring-2027.tex)

The 21-slide deck follows the
[Contrastive Learning lecture](../CHEME-5820-L14a-Lecture-ContrastiveLearning-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L14a/` in the repository.
The `make figures` command copies the figure PDF from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–4 | Title, learning objectives, the example, and the introduction |
| 5–6 | Learn from Pairs |
| 7–9 | Collapse |
| 10–12 | The InfoNCE Loss |
| 13–14 | What the Gradient Does |
| 15–18 | The Choices That Matter |
| 19–20 | What Did the Encoder Learn?, with the example |
| 21 | Summary |

The LaTeX source has a note on slides 2–21 that names the lecture or example passages that the slide covers. The
notes do not appear in the PDF. The last sentence of slide 17, about the collapsed encoder, combines two
passages of the lecture. The lecture has no Lab section, so the deck has no Lab slide.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L14a-Lecture-ContrastiveLearning-Spring-2027.ipynb | `49cfd209524f28f4fce15d8835fcffdcb847ee303992ee51b7dc2cd9b852b76a` |
| CHEME-5820-L14a-Example-DigitsWithoutLabels-Spring-2027.ipynb | `3977dbcb1a54b2804ca6d39e1d2bc97ca09760994f0ec78f6f9d2e5b08505576` |
