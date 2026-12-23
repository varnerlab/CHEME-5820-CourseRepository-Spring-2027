# L3c lecture slides

[PDF deck](CHEME-5820-L3c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L3c-Slides-Spring-2027.tex)

The 28-slide deck follows [Bayesian Decision-Making at the Pit Wall](../CHEME-5820-L3c-Lecture-CalibrationAndDecisions-Spring-2027.ipynb).
Pause on slide 2 for an initial call and on slide 8 for a second vote.
For a shorter session, go from slide 24 to the summary on slide 28.

This December 22, 2026 draft awaits instructor review.

## Build

Run this command from the slides directory.

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L3c/` in the repository.
The `make figures` command copies the figure PDFs from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Sochi, the first call and the learning objectives |
| 4–6 | Time losses and the decision threshold |
| 7–9 | Sector times, the frequency table and Bayes' rule |
| 10–11 | Value of information and the semiconductor example |
| 12–14 | Expected cost, clerk review and the 126 validation digits |
| 15–19 | Calibration near a threshold, reliability diagrams and expected calibration error |
| 20–24 | Scoring rules, temperature scaling and the inspector's decision |
| 25–27 | Further reading on log loss, the Brier score and ordered answers |
| 28 | Summary and return to the pit wall |

The LaTeX source has a note on slides 2–28 that names the lecture passages that the slide covers. The
notes do not appear in the PDF.

## Source notebooks

The table records the SHA-256 checksums of the notebooks used to build the deck.

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L3c-Lecture-CalibrationAndDecisions-Spring-2027.ipynb | `5ab43dcdddbbe77f3055190e721e25e12dca29958add26cb12fa354769c2c9fd` |
| CHEME-5820-L3c-Example-OverconfidentDigits-Spring-2027.ipynb | `f0b5bb893e75f6e06a397c6c60852f6470494025eb4a9675284b5787f8fe6cda` |
