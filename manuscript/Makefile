# TeX Live on Linux puts its binaries on PATH; fall back to plain names.
PDFLATEX ?= $(or $(shell command -v pdflatex 2>/dev/null),pdflatex)
BIBTEX   ?= $(or $(shell command -v bibtex 2>/dev/null),bibtex)
PYTHON   ?= python3
TARGET    = manuscript
SUPP      = supplementary

.PHONY: all pdf supplementary tables reports check test clean check-tex adapt figures

all: tables figures pdf supplementary

pdf: $(TARGET).pdf
supplementary: $(SUPP).pdf

# ----------------------------------------------------------------
# Results collection: experiments/*/results.json -> results/ ->
# tables/ and reports/.  The adapter normalises each experiment's
# native JSON into the manuscript schema (results/ is git-ignored);
# the collector prefers those adapted files.  Generated tables and
# reports are committed so the PDF builds from a checkout that has
# no experiment worktrees; rerun this to refresh.
# ----------------------------------------------------------------
tables: adapt
	$(PYTHON) scripts/collect_results.py

adapt:
	$(PYTHON) scripts/adapt_results.py

reports: tables

# Main-text figures: results/*.json -> figures/*.pdf (stdlib-only PDF writer).
figures: adapt
	$(PYTHON) scripts/make_figures.py

# ----------------------------------------------------------------
# Compilation
# ----------------------------------------------------------------
check-tex:
	@command -v $(firstword $(PDFLATEX)) >/dev/null 2>&1 || { \
	  echo "ERROR: pdflatex not found on PATH. Install TeX Live (e.g. apt install texlive-latex-recommended) or run 'make check' for the compile-free validation."; \
	  exit 1; }

$(TARGET).pdf: check-tex $(TARGET).tex references.bib naturestyle.bst \
               $(wildcard sections/*.tex) $(wildcard sections/findings/*.tex) \
               $(wildcard tables/*.tex) $(wildcard reports/*.tex)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET).tex
	$(BIBTEX) $(TARGET)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET).tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET).tex

$(SUPP).pdf: check-tex $(SUPP).tex references.bib naturestyle.bst \
             $(wildcard sections/*.tex) $(wildcard tables/*.tex) \
             $(wildcard reports/*.tex)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(SUPP).tex
	$(BIBTEX) $(SUPP)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(SUPP).tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(SUPP).tex

# ----------------------------------------------------------------
# Compile-free checks (work without TeX Live)
# ----------------------------------------------------------------
check: tables figures
	$(PYTHON) scripts/check_latex.py
	$(PYTHON) -m unittest discover -s tests -v

test:
	$(PYTHON) -m unittest discover -s tests -v

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls \
	      *.fdb_latexmk *.synctex.gz *.brf $(TARGET).pdf $(SUPP).pdf
