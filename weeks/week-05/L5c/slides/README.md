# L5c lecture slides

[PDF deck](CHEME-5820-L5c-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L5c-Slides-Spring-2027.tex)

The 22-slide deck follows the
[Introduction to Classical Hopfield Networks lecture](../CHEME-5820-L5c-Lecture-ClassicalHopfieldNetworks-Spring-2027.ipynb)
section by section.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L5c/` in the repository.
The `make figures` command converts the SVG figures in the lecture's `figs` folder to PDF files in
`assets/`. This command needs `rsvg-convert`.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4–6 | Origin story: McCulloch-Pitts Neurons |
| 7–10 | Classical Hopfield Networks, and Encoding memories into a Hopfield network |
| 11–15 | Algorithm: Memory retrieval |
| 16–18 | Convergence and Retrieval Guarantees |
| 19 | Practical failure modes |
| 20 | Example, with the result of our run of Tasks 1–2 of the companion example |
| 21 | Lab |
| 22 | Summary |

The LaTeX source has a note on slides 2–22 that names the lecture passages that the slide covers. The
notes do not appear in the PDF. Slide 15 says that the state stability check can stop too early. The lecture says that this check ensures convergence. A neuron that the random updates have not chosen can still change. The deck shows the energy landscape (slide 12) after the energy (slide 11). The lecture shows the figure first. On slide 20, we tested the example with 20,000 random choices of the images: 16 runs ended at a state that was not the stored image.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L5c-Lecture-ClassicalHopfieldNetworks-Spring-2027.ipynb | `2bd378e98cb2bd091c3c33c7473f92152d3b4af124c0ee9193ddce3263fc04cb` |
| CHEME-5820-L5c-Example-ClassicalHopfieldNetworks-Spring-2027.ipynb | `5e4050b001b43c3f96c7577907797e1c530d387b347afd5593a8935071dcafa5` |
| CHEME-5820-L5c-Advanced-HebbianLearningProof-Spring-2027.ipynb | `e83bce93d54b6ed4b67ad3e834faf8702498f7b88d2e6fd127320e7f6749ed15` |
