# L8a lecture slides

[PDF deck](CHEME-5820-L8a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L8a-Slides-Spring-2027.tex)

The 19-slide deck follows the
[Feedforward Neural Networks lecture](../CHEME-5820-L8a-Lecture-FeedforwardNetworks-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF
is written to this directory, and the intermediate files go to `build/slides/L8a/` in the
repository. The `make figures` command converts the figure in the lecture's `figs` folder from SVG
to PDF, writes the PDF to `assets/`, and needs `rsvg-convert`. The deck crops the white margins of
the figure.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–7 | Feedforward Neural Networks |
| 8–11 | Function Composition |
| 12–15 | How Many Parameters? and training |
| 16 | The example |
| 17–18 | Strengths and Weaknesses |
| 19 | Summary |

The LaTeX source has a note on slides 2–19 that names the lecture passages that the slide covers.
The notes do not appear in the PDF. The table on slide 7 comes from the companion activation
functions notebook. Slides 13 to 15 follow the companion backpropagation notebook. The two parameter
counts on slides 12 and 16 come from the lecture's formula. The accuracies on slide 16 come from a
run of the example with the saved network: 89.94% on the training images and 89.90% on the test
images. Slide 17 states two conditions of the universal approximation theorem that the lecture does
not state: a closed and bounded set, and a suitable activation function.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L8a-Lecture-FeedforwardNetworks-Spring-2027.ipynb | `ef3c8791602e2cea6d5c531cd3cd5c920da1de6097a508e6514b21217d07ad2c` |
| CHEME-5820-L8a-Example-FeedforwardDigits-Spring-2027.ipynb | `6045fe860cd454af4b2d184e0c6da42b009a5926668c459fce04a174da1a1c8d` |
| CHEME-5820-L8a-Advanced-Backpropagation-Spring-2027.ipynb | `1acb280242f209c09f732f29a87b92e5b724b8fdaa4c1fb5bc37979d1a00e6bc` |
| CHEME-5820-L8a-Advanced-ActivationFunctions-Spring-2027.ipynb | `95ba01f065e711c99fa0ca0ba56f2cfe6fe6e8cd39ffb92976e291e5efb1ef4e` |
