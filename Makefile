# One command per stage (repo_guidelines.md, section 3). `make help` lists the targets.
PY ?= python
SPACE ?= fast
HMM_INPUTS ?= A
RESULTS ?= results/corrlib_15min
# An earlier run with Leg 1, cited in the tables' notes when $(RESULTS) has none.
LEG1_RESULTS ?=
# build_log.csv of the run's feature build, for the paper's pair-coverage numbers.
BUILD_LOG ?=
# Risk-management section: the headline run (eigenvalue-floored forecasts) and the same run as delivered.
RISK_RUN ?= results/risk/full_pit_leg2_floor0.1_2015_2026_s0
RISK_RAW_RUN ?= results/risk/full_pit_leg2_2015_2026_s0

.PHONY: help install test features model-inputs model denoised hmm-diagnostics modal-inputs modal-fit modal-status \
        modal-evaluate modal-get risk-sim risk-book risk-paper tables figures paper slides all clean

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
	$(PY) analysis/run_corrlib.py fit --space $(SPACE) --hmm-inputs $(HMM_INPUTS)
	$(PY) analysis/run_corrlib.py evaluate --space $(SPACE) --hmm-inputs $(HMM_INPUTS)

denoised:  ## BMN-denoised features from the daily blocks -> data/features/denoised_bmn/, data/model_inputs/
	$(PY) data/scripts/build_denoised.py

hmm-diagnostics:  ## HMM input sets compared per window (HMM_INPUTS=A,B,D) -> results/hmm_inputs/
	$(PY) analysis/hmm_diagnostics.py --sets $(HMM_INPUTS)

modal-inputs:  ## model inputs on Modal (volume saf-model holds /features)
	modal run analysis/modal_corrlib.py --stage inputs

modal-fit:  ## deploy, then spawn every window on Modal (survives the client exiting)
	modal deploy analysis/modal_corrlib.py
	modal run analysis/modal_corrlib.py --stage fit --spawn --space $(SPACE) --hmm-inputs $(HMM_INPUTS)

modal-status:  ## windows done on Modal
	modal run analysis/modal_corrlib.py --stage status

modal-evaluate:  ## evaluation on Modal, then copy the results here
	modal run analysis/modal_corrlib.py --stage evaluate --space $(SPACE) --hmm-inputs $(HMM_INPUTS)
	modal volume get --force saf-model /results/corrlib_15min results/

risk-sim:  ## simulated-alpha, risk-managed book on a synthetic market -> results/risk/ (docs/risk/SPEC.md)
	$(PY) analysis/run_risk_simulation.py

risk-book:  ## the same book on the point-in-time S&P 500 with corrlib's forecasts (data/forecasts_har_blt_leg2, crsp, ff)
	$(PY) analysis/run_risk_book.py

risk-paper:  ## risk-management section: tables and figures from $(RISK_RUN), then paper/risk.pdf
	$(PY) analysis/make_risk_paper.py --run $(RISK_RUN) $(if $(RISK_RAW_RUN),--raw-run $(RISK_RAW_RUN))
	latexmk -pdf -cd -interaction=nonstopmode paper/risk.tex

tables:  ## paper/tables/*.tex from $(RESULTS)/
	$(PY) analysis/make_tables.py --results $(RESULTS) $(if $(LEG1_RESULTS),--leg1-results $(LEG1_RESULTS)) $(if $(BUILD_LOG),--build-log $(BUILD_LOG))

figures:  ## paper/figures/*.pdf from $(RESULTS)/
	$(PY) analysis/make_figures.py --results $(RESULTS)

paper: tables figures  ## whitepaper PDF (paper/final.pdf)
	latexmk -pdf -cd -interaction=nonstopmode paper/final.tex

slides: tables figures  ## presentation PDF (slides/slides.pdf)
	latexmk -pdf -cd -interaction=nonstopmode slides/slides.tex

all: tables figures paper slides  ## tables, paper and slides

clean:  ## LaTeX build files
	latexmk -C -cd paper/final.tex slides/slides.tex
