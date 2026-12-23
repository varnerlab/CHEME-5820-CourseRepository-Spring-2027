# L7c lecture slides

[PDF deck](CHEME-5820-L7c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L7c-Slides-Spring-2027.tex)

The 23-slide deck follows the
[Energy Methods in Generative AI lecture](../CHEME-5820-L7c-Lecture-EnergyMethods-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF
is written to this directory, and the intermediate files go to `build/slides/L7c/` in the
repository. The `make figures` command copies the figure of the stochastic attention update from the
lecture's `figs` folder to `assets/`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the examples |
| 4–5 | Review: The Energy Perspective |
| 6–7 | Energy-Based Models: The General Framework |
| 8–13 | From Retrieval to Generation: Langevin Dynamics |
| 14 | The first example |
| 15 | Properties |
| 16–19 | Classifiers as Energy Models |
| 20 | The second example |
| 21 | The Bigger Picture |
| 22 | Lab |
| 23 | Summary |

The LaTeX source has a note on slides 2–23 that names the lecture passages that the slide covers.
The notes do not appear in the PDF. The deck does not use the lecture's second figure, which shows
the inverse temperature spectrum, because the signal-to-noise labels in that figure do not agree
with each other. Slide 13 gives the same comparison in a table. The caption on slide 11 states the
noise amplitude, because the label in the figure gives a different scaling. The results on slides 14
and 20 come from the two examples. The three steps on slide 22 come from the L7d lab.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L7c-Lecture-EnergyMethods-Spring-2027.ipynb | `d2eb416a44231cef8d0ba0e096255c079efe9251c4dc55669fb357e82442e605` |
| CHEME-5820-L7c-Example-StochasticAttentionDigits-Spring-2027.ipynb | `cde4dffa281e59e800bad6e8a783e48c7fbbcfe150df19e0b304bd99ae88f4f2` |
| CHEME-5820-L7c-Example-JointEnergyModelDigits-Spring-2027.ipynb | `38dbca92825c1829d2b596454417311f611c77c09770d4d6dcf3f14d54ef5ba6` |
| CHEME-5820-L7c-Advanced-LangevinConvergence-Spring-2027.ipynb | `9c7b5ad9f9ad9d38475a78639853efe3591ded7299f8095b280e74c1faa01d3e` |
| CHEME-5820-L7d-Lab-StochasticAttention-Spring-2027.ipynb | `722324dcbad841585b3ef051d6e797f3d68136a7ad3bfc6a128053789ac6fb3b` |
