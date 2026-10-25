PY ?= python

.PHONY: test test-fast selftest configs dry-run rebuild lint

test:            ## full test suite (needs pytest)
	$(PY) -m pytest -q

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
