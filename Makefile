# GeomHerd — one-command runners.
.PHONY: help install smoke tests clean \
        experiment-01 experiment-02 experiment-03 experiment-04 \
        experiment-05 experiment-06 experiment-07 experiment-08 \
        pipeline pipeline-offline pack

PYTHON ?= python

help:
	@echo "GeomHerd — common targets:"
	@echo "  make install            install runtime deps + editable package"
	@echo "  make smoke              import sanity check + minimal ABM (~30 s)"
	@echo "  make tests              full pytest suite"
	@echo "  make experiment-NN      run experiment NN (NN ∈ 01..08)"
	@echo "  make pipeline           run all eight canonical experiments"
	@echo "  make pipeline-offline   run only experiments that need no external API"
	@echo "  make clean              remove results/ and caches"
	@echo "  make pack               produce tar.gz for sharing"

install:
	$(PYTHON) -m pip install -U pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

smoke:
	$(PYTHON) -c "import geom_herd; print('geom_herd', geom_herd.__version__)"
	$(PYTHON) -m pytest -q tests/test_imports.py tests/test_smoke.py

tests:
	$(PYTHON) -m pytest -q

experiment-01: ; $(PYTHON) experiments/01_abm_validation.py
experiment-02: ; $(PYTHON) experiments/02_csad_curvature_bridge.py
experiment-03: ; $(PYTHON) experiments/03_agent_saturation_sweep.py
experiment-04: ; $(PYTHON) experiments/04_real_saturation_calibration.py
experiment-05: ; $(PYTHON) experiments/05_ews_liquidation_auc.py
experiment-06: ; $(PYTHON) experiments/06_llm_sweep.py
experiment-07:
	$(PYTHON) experiments/build_abm_corpus.py
	$(PYTHON) experiments/07_transformer_forecasting.py
experiment-08: ; $(PYTHON) experiments/08_strategy_comparison.py

pipeline:
	$(PYTHON) experiments/run_paper_pipeline.py

pipeline-offline:
	$(PYTHON) experiments/run_paper_pipeline.py --offline

clean:
	rm -rf results/ data/abm_corpus.npz .cache/ __pycache__/ */__pycache__/ */*/__pycache__/
	find . -name "*.pyc" -delete
	find . -name ".pytest_cache" -type d -exec rm -rf {} +

pack:
	tar --exclude='.git' --exclude='.venv' --exclude='__pycache__' \
	    --exclude='results' --exclude='.cache' --exclude='*.pyc' \
	    -czf geom-herd-$(shell date +%Y%m%d).tar.gz \
	    -C .. geom-herd
	@ls -lh geom-herd-$(shell date +%Y%m%d).tar.gz
