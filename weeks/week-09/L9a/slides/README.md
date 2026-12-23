# L9a lecture slides

[PDF deck](CHEME-5820-L9a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L9a-Slides-Spring-2027.tex)

The 22-slide deck follows the
[Text Embeddings lecture](../CHEME-5820-L9a-Lecture-BagOfWordsAndCBOW-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF
is written to this directory, and the intermediate files go to `build/slides/L9a/` in the
repository. The `make figures` command converts the figure in the lecture's `figs` folder from SVG
to PDF, writes the PDF to `assets/`, and needs `rsvg-convert`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the examples |
| 4–5 | Tokens and Vocabulary |
| 6–7 | Bag of Words (BoW) |
| 8–9 | Term Frequency-Inverse Document Frequency (TF-IDF) |
| 10–11 | Pointwise Mutual Information (PMI) |
| 12 | The first example |
| 13–16 | Continuous Bag of Words (CBOW): the figure and Architecture |
| 17–18 | Training |
| 19–20 | Extracting the Embeddings |
| 21 | The second example |
| 22 | Summary |

The LaTeX source has a note on slides 2–22 that names the lecture passages that the slide covers.
The notes do not appear in the PDF. The lecture uses the same symbol for the number of documents and
for the number of word and context pairs. Slide 10 uses a separate symbol for the number of pairs.
The numbers on slide 12 come from a run of the first example. Both cosine calculations count the
start and end tokens. The TF-IDF calculation uses a smoothed inverse document frequency. The PMI
calculation uses a window of two tokens on each side, and does not count the start and end tokens.
The second example starts from random weights, and its results change from run to run. Slide 21
reports typical values from 200 runs with the settings of the example. The prediction error on slide
18 comes from the companion advanced notebook.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L9a-Lecture-BagOfWordsAndCBOW-Spring-2027.ipynb | `01d69a618c156920ca5aeaff0344c1be980e271889e2f85bc9b93452d6a53dcd` |
| CHEME-5820-L9a-Example-BagOfWords-Spring-2027.ipynb | `48e73bce6b02f4b355d513f46c3b2829a9cd8d11d2d6311780aed65249bc3c0e` |
| CHEME-5820-L9a-Example-CBOW-Spring-2027.ipynb | `4004e183e1956ab2e210ae080fdf1515ecb23032e0be09a4b5fd88b9b4343544` |
| CHEME-5820-L9a-Advanced-CBOWStochasticGradientDescent-Spring-2027.ipynb | `605bb3ee0fb9cceaa52e328b8c24932aa3107782381dd65140aa3a54ea409fb5` |
