# GeomHerd — convenience targets. See README.md for the full story.
# Usage: make <target>   (e.g. `make install-fast && make selftest`)
PY ?= python
WORKERS ?= 8
RESULTS ?= results

.DEFAULT_GOAL := help
.PHONY: help install install-dev selftest smoke cache paper figures gate clean

help:            ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  %-14s %s\n", $$1, $$2}'
	@echo ""
	@echo "  vars: PY=$(PY)  WORKERS=$(WORKERS)  RESULTS=$(RESULTS)"

install:         ## editable install (core: numpy, POT, scipy, pandas, pyyaml, networkx)
	$(PY) -m pip install -e .

install-dev:     ## + matplotlib (figures extra) + pytest (dev extra)
	$(PY) -m pip install -e ".[figures,dev]"

selftest:        ## fast test suite, no pytest required (~40s)
	$(PY) scripts/selftest.py

smoke:           ## wiring check on a tiny run (~3 min)
	$(PY) experiments/E01_lead_time_cws/run.py --smoke --workers $(WORKERS) --results $(RESULTS)

cache:           ## the one expensive step: populate the trace cache (resumable)
	$(PY) scripts/build_cache.py --workers $(WORKERS)

paper:           ## full reproduction: selftest -> cache -> experiments -> gate
	./run.sh

figures:         ## rebuild the money figure from results/
	$(PY) scripts/make_money_figure.py

gate:            ## evaluate the claim ledger (non-zero exit on failure)
	$(PY) scripts/run_gate.py --results $(RESULTS)

clean:           ## remove build cruft (keeps cache/ and results/)
	rm -rf build dist *.egg-info .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
