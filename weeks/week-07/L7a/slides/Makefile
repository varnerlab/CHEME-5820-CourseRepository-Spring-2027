TEXFILE := CHEME-5820-L7a-Slides-Spring-2027.tex
PDF := $(TEXFILE:.tex=.pdf)
STEM := $(basename $(TEXFILE))

LATEXMK ?= latexmk
LATEX_FLAGS ?= -interaction=nonstopmode -halt-on-error
RSVG ?= rsvg-convert
BUILD_DIR ?= ../../../../build/slides/L7a

STYLES := vnslides.sty vnslides-base.sty vnflow.sty
SEAL := assets/cornell-seal.pdf
FIGURES := assets/Fig-Boltzmann-Machine-Schematic.pdf assets/Fig-Restricted-Boltzmann-Machine-Schematic.pdf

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
assets/Fig-Boltzmann-Machine-Schematic.pdf: ../figs/Fig-Boltzmann-Machine-Schematic.svg
	mkdir -p assets
	sed 's/<text /<text xml:space="preserve" /' $< | $(RSVG) -f pdf -o $@

assets/Fig-Restricted-Boltzmann-Machine-Schematic.pdf: ../figs/Fig-Restricted-Boltzmann-Machine-Schematic.svg
	mkdir -p assets
	sed 's/<text /<text xml:space="preserve" /' $< | $(RSVG) -f pdf -o $@

clean:
	$(LATEXMK) -outdir=$(BUILD_DIR) -c $(TEXFILE)
	$(RM) $(BUILD_DIR)/$(STEM).nav $(BUILD_DIR)/$(STEM).snm $(BUILD_DIR)/$(STEM).vrb

distclean: clean
	$(RM) $(PDF) $(BUILD_DIR)/$(PDF)
