# L13c lecture slides

[PDF deck](CHEME-5820-L13c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L13c-Slides-Spring-2027.tex)

The 23-slide deck follows the
[Structured State Space (S4) Models lecture](../CHEME-5820-L13c-Lecture-StructuredStateSpaceModels-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L13c/` in the repository.
The `make figures` command copies the two figure PDFs from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–4 | Title, learning objectives, the example, and the two passages of the introduction |
| 5–8 | From a Fixed Memory to a Learned Memory |
| 9–11 | A Diagonal State Matrix |
| 12–13 | Stable for Any Parameters |
| 14–15 | One Layer, Two Ways |
| 16–19 | Deep S4 Models, with the algorithm |
| 20–21 | S4 Next to Attention |
| 22 | Example: A Language Model without Attention |
| 23 | Summary |

The LaTeX source has a note on slides 2–23 that names the lecture or example passages that the slide covers. The
notes do not appear in the PDF. The numbers on slide 22 come from the text of the example notebook. The
lecture has no Lab section, so the deck has no Lab slide.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L13c-Lecture-StructuredStateSpaceModels-Spring-2027.ipynb | `e036c101ceb6bb652831c65deb45696cc5769c6498b08cbb5abde2b10763fe04` |
| CHEME-5820-L13c-Example-S4LanguageModel-Spring-2027.ipynb | `cb3da3ade2ebfa6a69e233eeca45dc5257bca1531a2a4f2134a040e09ba63913` |
| CHEME-5820-L13c-Advanced-KernelGradient-Spring-2027.ipynb | `148ecb9db2581ad50b627951caa98514c34f8af945532a63015d651a59493a4a` |
