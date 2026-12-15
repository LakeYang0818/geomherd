PY ?= python
WORKERS ?= 8
E02 = experiments/E02_lead_time_cws_recall

.PHONY: test selftest paper-assets restored cr-geometry replicate flat lint

test:            ## full test suite (needs pytest)
	$(PY) -m pytest -q

selftest:        ## same tests without pytest
	$(PY) scripts/selftest.py

paper-assets:    ## every number, table and figure in the paper, from frozen results
	$(PY) scripts/camera_ready_analyses.py
	$(PY) scripts/lower_threshold_timing.py
	$(PY) scripts/paired_by_comparator.py
	$(PY) scripts/emit_camera_ready.py
	$(PY) scripts/make_money_figure.py
	$(PY) scripts/make_fig_trace.py
	$(PY) scripts/make_restored_figures.py summarise
	$(PY) scripts/make_restored_figures.py figures
	mkdir -p paper/figures && cp figures/fig1_trace.pdf figures/fig2_money.pdf figures/fig3_restored.pdf \
	    figures/figA_snapshots.pdf figures/figA_trace.pdf paper/figures/
	cp paper/tex_AAAI/*.tex paper/tex_Arxiv/
	$(PY) scripts/check_macros_fresh.py --auto paper/auto --results .

restored:         ## recompute the V_eff and Vicsek series behind Figure 3 (~30 min on 2 cores)
	$(PY) scripts/make_restored_figures.py vicsek --workers $(WORKERS)
	$(PY) scripts/make_restored_figures.py veff --workers $(WORKERS)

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
