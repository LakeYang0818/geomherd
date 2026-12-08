PY ?= python
WORKERS ?= 8
E02 = experiments/E02_lead_time_cws_recall

.PHONY: test selftest paper-assets cr-runs figures lint

test:            ## full test suite (needs pytest)
	$(PY) -m pytest -q

selftest:        ## same tests without pytest
	$(PY) scripts/selftest.py

paper-assets:    ## every number, table and figure in the paper, from frozen results
	$(PY) scripts/camera_ready_analyses.py
	$(PY) scripts/emit_camera_ready.py
	$(PY) scripts/make_money_figure.py
	$(PY) scripts/make_fig_trace.py
	mkdir -p paper/figures && cp figures/fig1_trace.pdf figures/fig2_money.pdf paper/figures/
	$(PY) scripts/check_macros_fresh.py --auto paper/auto --results .

cr-runs:         ## the camera-ready runs that need the geometry cache
	$(PY) $(E02)/run.py --config $(E02)/config_cr_one_minus_w.yaml --results results_camera_ready_runs/one_minus_w --cache cache/traces --workers $(WORKERS)
	$(PY) $(E02)/run.py --config $(E02)/config_cr_neg_log_w.yaml --results results_camera_ready_runs/neg_log_w --cache cache/traces --workers $(WORKERS)
	$(PY) $(E02)/run.py --config $(E02)/config_cr_chance_adjusted.yaml --results results_camera_ready_runs/chance_adjusted --cache cache/traces --workers $(WORKERS)
	$(PY) experiments/E05_calibration_sweep/run.py --config experiments/E05_calibration_sweep/config_cr_submission.yaml --results results_camera_ready_runs/calibration --cache cache/traces --workers $(WORKERS)
	$(PY) scripts/matched_far_lead.py --cache cache/traces --hash 42b06532a0bfd139

lint:
	$(PY) -m ruff check geomherd geomherd_ext scripts tests
