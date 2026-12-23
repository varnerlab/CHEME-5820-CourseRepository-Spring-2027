# L16a lecture slides

[PDF deck](CHEME-5820-L16a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L16a-Slides-Spring-2027.tex)

The 22-slide deck follows the
[System Two: Plan with a World Model lecture](../CHEME-5820-L16a-Lecture-PlanningWithWorldModels-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF
is written to this directory, and the intermediate files go to `build/slides/L16a/` in the
repository. The `make figures` command copies the figure PDF from the lecture's `figs` folder to
`assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4 | Introduction |
| 5–6 | Fast and Slow Decisions |
| 7–9 | The Planning Problem |
| 10–13 | Search for a Plan, with the example |
| 14–16 | Plan Again |
| 17–19 | When the Planner Fools Itself |
| 20 | Goals in the Embedding |
| 21–22 | Summary |

The LaTeX source has a note on slides 2–22 that names the lecture passages that the slide covers.
The notes do not appear in the PDF. Slide 17 writes out a sum that the lecture gives in words: the
predicted cost of a plan is its true cost plus the error of the model.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L16a-Lecture-PlanningWithWorldModels-Spring-2027.ipynb | `6a21fcfc4e926e77c652d29ad66634f937d46a400558284d4a87a8ff69a2fa77` |
| CHEME-5820-L16a-Example-PlanTankTemperature-Spring-2027.ipynb | `b3e6668718fa3fc3d81ef15954dd07967fbfae6bc24391ffe2afb952c347ed47` |
