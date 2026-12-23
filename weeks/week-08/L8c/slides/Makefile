TEXFILE := CHEME-5820-L8c-Slides-Spring-2027.tex
PDF := $(TEXFILE:.tex=.pdf)
STEM := $(basename $(TEXFILE))

LATEXMK ?= latexmk
LATEX_FLAGS ?= -interaction=nonstopmode -halt-on-error
BUILD_DIR ?= ../../../../build/slides/L8c

STYLES := vnslides.sty vnslides-base.sty vnflow.sty
SEAL := assets/cornell-seal.pdf
FIGURES := assets/Fig-Score-Slope.pdf assets/Fig-Noise-Levels.pdf

.DEFAULT_GOAL := slides
.PHONY: slides figures clean distclean
slides: $(PDF)
figures: $(FIGURES)

$(PDF): $(TEXFILE) $(STYLES) $(SEAL) $(FIGURES)
	mkdir -p $(BUILD_DIR)
	$(LATEXMK) -xelatex -outdir=$(BUILD_DIR) $(LATEX_FLAGS) $(TEXFILE)
	cp $(BUILD_DIR)/$(PDF) $(PDF)

# Both lecture figures are drawn in TikZ. Each figure folder builds the light PDF
# for notes and slides, which is copied here unchanged.
assets/Fig-Score-Slope.pdf: ../figs/Fig-Score-Slope/Fig-Score-Slope.pdf
	mkdir -p assets
	cp $< $@

assets/Fig-Noise-Levels.pdf: ../figs/Fig-Noise-Levels/Fig-Noise-Levels.pdf
	mkdir -p assets
	cp $< $@

clean:
	$(LATEXMK) -outdir=$(BUILD_DIR) -c $(TEXFILE)
	$(RM) $(BUILD_DIR)/$(STEM).nav $(BUILD_DIR)/$(STEM).snm $(BUILD_DIR)/$(STEM).vrb

distclean: clean
	$(RM) $(PDF) $(BUILD_DIR)/$(PDF)
