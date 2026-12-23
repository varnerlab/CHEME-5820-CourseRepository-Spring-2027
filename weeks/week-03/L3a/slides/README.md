# L3a lecture slides

[PDF deck](CHEME-5820-L3a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L3a-Slides-Spring-2027.tex)

The 24-slide deck follows the
[Softmax Regression lecture](../CHEME-5820-L3a-Lecture-SoftmaxRegression-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L3a/` in the repository.
The `make figures` command copies the figure PDF from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–6 | Several Classes |
| 7–8 | Derivation |
| 9 | Inverse Temperature |
| 10 | Computing the Softmax |
| 11–12 | Maximum Likelihood and the Cross-Entropy Loss |
| 13–14 | The Gradient of the Cross-Entropy Loss |
| 15–16 | Fixing the Weights of One Class at Zero |
| 17–18 | Regularization: Preventing Overfitting |
| 19–21 | Minibatch Stochastic Gradient Descent |
| 22 | Two Classes: Logistic Regression |
| 23 | Example, with results from Tasks 1–3 of the companion example |
| 24 | Summary |

The LaTeX source has a note on slides 2–24 that names the lecture passages that the slide covers. The
notes do not appear in the PDF. Slide 10 writes out the cancellation that the lecture gives in words.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L3a-Lecture-SoftmaxRegression-Spring-2027.ipynb | `ccdd91e896ea27f4a9631135708d81936ca561802ac65075041a70dfdcccbebd` |
| CHEME-5820-L3a-Example-SoftmaxDigits-Spring-2027.ipynb | `aef1f6e1fb4d5f5acf62775fb92b7fd92f42685d2fbbdd06d34c92b456a86680` |
