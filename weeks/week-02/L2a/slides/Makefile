TEXFILE := CHEME-5820-L2a-Slides-Spring-2027.tex
PDF := $(TEXFILE:.tex=.pdf)
STEM := $(basename $(TEXFILE))

LATEXMK ?= latexmk
LATEX_FLAGS ?= -interaction=nonstopmode -halt-on-error
BUILD_DIR ?= ../../../../build/slides/L2a

STYLES := vnslides.sty vnslides-base.sty vnflow.sty
SEAL := assets/cornell-seal.pdf
FIGURES := assets/Fig-TwoRings-KMeans.png assets/Fig-Laplacian-Matrices.pdf assets/Fig-Components-Small.pdf assets/Fig-Lone-Point.pdf assets/Fig-Rings-Steps.pdf

.DEFAULT_GOAL := slides
.PHONY: slides figures clean distclean
slides: $(PDF)
figures: $(FIGURES)

$(PDF): $(TEXFILE) $(STYLES) $(SEAL) $(FIGURES)
	mkdir -p $(BUILD_DIR)
	$(LATEXMK) -xelatex -outdir=$(BUILD_DIR) $(LATEX_FLAGS) $(TEXFILE)
	cp $(BUILD_DIR)/$(PDF) $(PDF)

# The figures come from the lecture's figs folder. An SVG figure is converted to a
# light PDF; a figure folder with a PDF is copied unchanged.
assets/Fig-TwoRings-KMeans.png: ../figs/Fig-TwoRings-KMeans.png
	mkdir -p assets
	cp $< $@

assets/Fig-Laplacian-Matrices.pdf: ../figs/Fig-Laplacian-Matrices/Fig-Laplacian-Matrices.pdf
	mkdir -p assets
	cp $< $@

assets/Fig-Components-Small.pdf: ../figs/Fig-Components-Small/Fig-Components-Small.pdf
	mkdir -p assets
	cp $< $@

assets/Fig-Lone-Point.pdf: ../figs/Fig-Lone-Point/Fig-Lone-Point.pdf
	mkdir -p assets
	cp $< $@

assets/Fig-Rings-Steps.pdf: ../figs/Fig-Rings-Steps/Fig-Rings-Steps.pdf
	mkdir -p assets
	cp $< $@

clean:
	$(LATEXMK) -outdir=$(BUILD_DIR) -c $(TEXFILE)
	$(RM) $(BUILD_DIR)/$(STEM).nav $(BUILD_DIR)/$(STEM).snm $(BUILD_DIR)/$(STEM).vrb

distclean: clean
	$(RM) $(PDF) $(BUILD_DIR)/$(PDF)
