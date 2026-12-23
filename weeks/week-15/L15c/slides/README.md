# L15c lecture slides

[PDF deck](CHEME-5820-L15c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L15c-Slides-Spring-2027.tex)

The 22-slide deck follows the
[System One: Let's Build Our Own Decision Model lecture](../CHEME-5820-L15c-Lecture-DecisionModels-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF
is written to this directory, and the intermediate files go to `build/slides/L15c/` in the
repository. The `make figures` command copies the figure PDF from the lecture's `figs` folder to
`assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4 | Introduction |
| 5–7 | Typed Questions, with the live demonstration on slide 7 |
| 8–11 | A Decision Model |
| 12–14 | Train for Honest Probabilities |
| 15–16 | What Does the Reader Bring?, with the example |
| 17–20 | When Can We Trust the Probabilities? |
| 21 | Fast Decisions and Slow Decisions |
| 22 | Summary |

The LaTeX source has a note on slides 2–22 that names the lecture passages that the slide covers.
The notes do not appear in the PDF. Slide 7 states only what the lecture says about the live
demonstration, and shows no results.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L15c-Lecture-DecisionModels-Spring-2027.ipynb | `5f3f9ed6ec418299ed996d60c6f3a214cbb0bd1f3267ef0fdd0250af2ad6730f` |
| CHEME-5820-L15c-Example-ShiftLogDecisions-Spring-2027.ipynb | `73837ec74d74fb7a98e971a121db5e88dc89eacc4f15fef69e141721a7e474ed` |
