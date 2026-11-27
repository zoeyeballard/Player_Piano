PYTHON=.venv/Scripts/python.exe

.PHONY: test svr cnn_tune oof final_fit notebook all

test:
	@$(PYTHON) -m pytest tests/contract tests/zoey -q

svr:
	@$(PYTHON) -m piano.zoey.svr_search

cnn_tune:
	@$(PYTHON) -m piano.zoey.lr_sweep

oof:
	@$(PYTHON) -m piano.zoey.oof_compare

final_fit:
	@$(PYTHON) -m piano.zoey.final_fit

notebook:
	@$(PYTHON) scripts/build_zoey_notebook.py
	@$(PYTHON) -m jupyter nbconvert --execute --to notebook --inplace notebooks/zoey_model_tuning.ipynb

all: test svr cnn_tune oof final_fit notebook
