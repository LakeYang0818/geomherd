PY ?= python
<<<<<<< HEAD
WORKERS ?= 8
E02 = experiments/E02_lead_time_cws_recall

.PHONY: test selftest paper-assets cr-geometry replicate flat lint
=======

.PHONY: test test-fast selftest configs dry-run rebuild lint
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f

test:            ## full test suite (needs pytest)
	$(PY) -m pytest -q

<<<<<<< HEAD
selftest:        ## same tests without pytest
	$(PY) scripts/selftest.py

paper-assets:    ## every number, table and figure in the paper, from frozen results
	$(PY) scripts/camera_ready_analyses.py
	$(PY) scripts/lower_threshold_timing.py
	$(PY) scripts/emit_camera_ready.py
	$(PY) scripts/make_money_figure.py
	$(PY) scripts/make_fig_trace.py
	mkdir -p paper/figures && cp figures/fig1_trace.pdf figures/fig2_money.pdf paper/figures/
	$(PY) scripts/check_macros_fresh.py --auto paper/auto --results .

cr-geometry:     ## re-simulate runs for the lead at matched FAR and the metric/chance variants (~1 h on 2 cores)
	$(PY) scripts/camera_ready_geometry.py lead --workers $(WORKERS)
	$(PY) scripts/camera_ready_geometry.py lead-extra --workers $(WORKERS)
	$(PY) scripts/camera_ready_geometry.py variants --workers $(WORKERS)
	$(PY) scripts/camera_ready_geometry.py summarise

lint:
	$(PY) -m ruff check geomherd geomherd_ext scripts tests

replicate:       ## fresh-seed replication of the headline results (all cores; see the script's docstring)
	$(PY) scripts/replicate_new_seeds.py --check
	$(PY) scripts/replicate_new_seeds.py

flat:            ## single-file sources: AAAI camera-ready and arXiv extended version (after paper-assets)
	mkdir -p paper/single_file
	cd paper && $(PY) ../scripts/flatten.py main_AAAI.tex single_file/main_AAAI.tex
	cd paper && $(PY) ../scripts/flatten.py main_arxiv.tex single_file/main_arxiv.tex
=======
test-fast:       ## unit tests only
	$(PY) -m pytest -q tests/unit

selftest:        ## same tests without pytest
	$(PY) scripts/selftest.py

configs:         ## regenerate every experiment config from prereg/rb1.json
	$(PY) scripts/write_configs.py --force

dry-run:         ## every rb1 guard, no compute
	$(PY) scripts/rebuild_rb1.py --dry-run

rebuild:         ## the locked rb1 run
	$(PY) scripts/rebuild_rb1.py --workers $${WORKERS:-8}

lint:
	$(PY) -m ruff check geomherd geomherd_ext scripts tests
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
