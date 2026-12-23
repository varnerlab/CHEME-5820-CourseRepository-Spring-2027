# L11a lecture slides

[PDF deck](CHEME-5820-L11a-Slides-Spring-2027.pdf) · [Editable LaTeX source](CHEME-5820-L11a-Slides-Spring-2027.tex)

The 22-slide deck follows the
[Spiking Neural Networks lecture](../CHEME-5820-L11a-Lecture-SpikingNeuralNetworks-Spring-2027.ipynb)
in its order.

**Status:** Draft, December 22, 2026. Not yet reviewed by the instructor.

## Build

Run this command from this directory:

```sh
make
```

The build needs XeLaTeX and `latexmk`. It uses Helvetica Neue when that font is installed. The PDF is
written to this directory, and the intermediate files go to `build/slides/L11a/` in the repository.
The `make figures` command converts the SVG figure in the lecture's `figs` folder to a light PDF
file in `assets/`, and needs `rsvg-convert`. Slide 15 shows only the store branch, the association
matrix, the recall branch, and the recalled value.

## Lecture coverage

| Slides | Lecture section |
|---|---|
| 1–3 | Title, learning objectives, and the example |
| 4 | Why Spiking Neural Networks? |
| 5–8 | The Leaky Integrate-and-Fire (LIF) Neuron |
| 9–10 | Networks of LIF Neurons |
| 11–13 | Encoding Information and Training Spiking Neural Networks |
| 14–18 | Application: H-Mem, Hebbian Memory on a LIF Layer |
| 19–20 | The example |
| 21 | How SNNs Compare to ANNs |
| 22 | Summary, with a link to the lab |

The LaTeX source has a note on slides 2–22 that names the lecture or example passages that the slide covers. The
notes do not appear in the PDF. The
mean correlations on slide 20 come from a run of the example code with its random seeds. The example notebook in the
repository has no saved outputs.

## Source notebooks

The deck was built from these versions of the notebooks (SHA-256):

| Notebook | SHA-256 |
|---|---|
| CHEME-5820-L11a-Lecture-SpikingNeuralNetworks-Spring-2027.ipynb | `f036eee0b39db1a4a58f08decd6835903ed0e22e1ae7a2db279baf219b4ea030` |
| CHEME-5820-L11a-Example-SpikingNeuralNetwork-Spring-2027.ipynb | `a5fe5ce2677f9883cf4636ff88492a80d3ae4e2e2201928cf741b0a993e9e7d3` |
| CHEME-5820-L11b-Lab-SpikingHebbianMemory-Spring-2027.ipynb | `67afd3602080390896ccea63c7ce7923798515e981e8baafd313c29b471d7abf` |
