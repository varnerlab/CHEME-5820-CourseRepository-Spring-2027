# L1a lecture slides

[PDF deck](CHEME-5820-L1a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L1a-Slides-Spring-2027.tex)

The 18-slide deck follows the
[What Can a Machine Learn from Data? lecture](../CHEME-5820-L1a-Lecture-CourseIntroduction-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L1a/` in the repository.
The `make figures` command copies the two figure PDFs from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–7 | Can one line of linear algebra remember, draw, and write? |
| 8–10 | What does a model learn from? |
| 11–12 | Where are we going? |
| 13–14 | How does the course work? |
| 15 | Demo |
| 16–17 | The companion example, which holds the results of the demo |
| 18 | Summary |

The LaTeX source has a note on slides 2–18 that names the lecture or example passages that it covers. The
notes do not appear in the PDF. The lecture notebook does
not give the results of the demo. Slides 16 and 17 take the results from the example notebook, so the
instructor should show both slides after the demo.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L1a-Lecture-CourseIntroduction-Spring-2027.ipynb | `d96bf1405842003a2d42674cb3798761501fe98b5b3b4f582c3e1b791ac17c9f` |
| CHEME-5820-L1a-Example-OneEquation-Spring-2027.ipynb | `b8922d89e326ffa0184f546e356a27f5531fa494ceb1ec578240f62def097f39` |
