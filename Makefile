PYTHON=.venv/Scripts/python.exe

.PHONY: clean test svr cnn_tune mlp_tune oof neural_compare final_fit notebook all

clean:
	@$(PYTHON) scripts/run_timed.py clean -- $(PYTHON) scripts/clean_zoey_artifacts.py

test:
	@$(PYTHON) scripts/run_timed.py test -- $(PYTHON) -m pytest tests/contract tests/zoey -q

svr:
	@$(PYTHON) scripts/run_timed.py svr -- $(PYTHON) -m piano.zoey.svr_search

cnn_tune:
	@$(PYTHON) scripts/run_timed.py cnn_tune -- $(PYTHON) -m piano.zoey.lr_sweep

mlp_tune: cnn_tune
	@$(PYTHON) scripts/run_timed.py mlp_tune -- $(PYTHON) -m piano.zoey.matched_tuning

oof: mlp_tune
	@$(PYTHON) scripts/run_timed.py oof -- $(PYTHON) -m piano.zoey.oof_compare

neural_compare: svr mlp_tune oof
	@$(PYTHON) scripts/run_timed.py neural_compare -- $(PYTHON) -m piano.zoey.compare_neural

final_fit: neural_compare
	@$(PYTHON) scripts/run_timed.py final_fit -- $(PYTHON) -m piano.zoey.final_fit

notebook: final_fit
	@$(PYTHON) scripts/run_timed.py notebook -- $(PYTHON) scripts/run_notebook.py

all:
	@$(PYTHON) scripts/run_timed.py all -- $(PYTHON) scripts/run_all.py
