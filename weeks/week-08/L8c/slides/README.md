# L8c lecture slides

[PDF deck](CHEME-5820-L8c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L8c-Slides-Spring-2027.tex)

The 22-slide deck follows the
[Score-Based Diffusion Models lecture](../CHEME-5820-L8c-Lecture-ScoreBasedDiffusion-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L8c/` in the repository.
The `make figures` command copies the two figure PDFs from the lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–8 | The Score |
| 9–10 | Denoising Score Matching |
| 11–16 | Noise Levels and Annealed Langevin Dynamics, with the example |
| 17–20 | From Annealed Langevin Dynamics to Diffusion Models |
| 21 | Lab |
| 22 | Summary |

The LaTeX source has a note on slides 2–22 that names the lecture passages that the slide covers. The
notes do not appear in the PDF. Three slides write out a step that the lecture gives in words: the log of the
density (slide 6), the sizes of the two Langevin steps (slide 15), and the weighted DDPM loss
(slide 18). The sentence about the noise step on slide 7 comes from the L7c lecture.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L8c-Lecture-ScoreBasedDiffusion-Spring-2027.ipynb | `8929fd892f27d3946834c775b65df5d795da6b24bf1e2bb12a98daaab02c1a95` |
| CHEME-5820-L8c-Example-DiffusionGaussianMixture-Spring-2027.ipynb | `50c51fb9063f9e3bb24fc989e75ef8d48d0e9a63373b28043dbe3c7b79b2dbba` |
| CHEME-5820-L8d-Lab-DiffusionVersusStochasticAttention-Spring-2027.ipynb | `6129b95dbb039c7d763ab5a177930beb5d1e04f408fdb2ccff5c6941b246f7c3` |
| CHEME-5820-L7c-Lecture-EnergyMethods-Spring-2027.ipynb | `d2eb416a44231cef8d0ba0e096255c079efe9251c4dc55669fb357e82442e605` |
