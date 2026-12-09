# One command per stage (repo_guidelines.md, section 3). `make help` lists the targets.
PY ?= python
SPACE ?= fast

.PHONY: help install test features model-inputs model modal-inputs modal-fit modal-status \
        modal-evaluate modal-get tables paper slides all clean

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

install:  ## saf + model extras + dev tools
	$(PY) -m pip install -r requirements-dev.txt

test:  ## every test (saf, model inputs, saf.corrlib)
	$(PY) -m pytest

features:  ## pair-month feature panel -> data/features/ (needs TAQ + WRDS pulls)
	$(PY) data/scripts/build_features.py

model-inputs:  ## data/features/ -> data/model_inputs/
	$(PY) data/scripts/build_model_inputs.py

model:  ## corrlib, every window then the evaluation, locally -> results/corrlib_15min/
	$(PY) analysis/run_corrlib.py fit --space $(SPACE)
	$(PY) analysis/run_corrlib.py evaluate --space $(SPACE)

modal-inputs:  ## model inputs on Modal (volume saf-model holds /features)
	modal run analysis/modal_corrlib.py --stage inputs

modal-fit:  ## every window in parallel on Modal, detached
	modal run --detach analysis/modal_corrlib.py --stage fit --space $(SPACE)

modal-status:  ## windows done on Modal
	modal run analysis/modal_corrlib.py --stage status

modal-evaluate:  ## evaluation on Modal, then copy the results here
	modal run analysis/modal_corrlib.py --stage evaluate --space $(SPACE)
	modal volume get --force saf-model /results/corrlib_15min results/

tables:  ## paper/tables/*.tex from results/corrlib_15min/
	$(PY) analysis/make_tables.py

paper: tables  ## whitepaper PDF (paper/main.pdf)
	latexmk -pdf -cd -interaction=nonstopmode paper/main.tex

slides: tables  ## presentation PDF (slides/slides.pdf)
	latexmk -pdf -cd -interaction=nonstopmode slides/slides.tex

all: tables paper slides  ## tables, paper and slides

clean:  ## LaTeX build files
	latexmk -C -cd paper/main.tex slides/slides.tex

.PHONY: section-5-2-erp section-5-2-erp-source

section-5-2-erp:  ## reproduce the three-model ERP regressions and Section 5.2 PDF
	$(PY) analysis/run_section_5_2_erp.py

section-5-2-erp-source:  ## rebuild the Section 5.2 LaTeX insert without compiling a PDF
	$(PY) analysis/build_section_5_2_erp.py --source-only
