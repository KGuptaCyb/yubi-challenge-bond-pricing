PYTHON ?= python3.12
VENV   := .venv
PY     := $(VENV)/bin/python
export PYTHONPATH := src
export PYTHONHASHSEED := 0

.PHONY: run test bench price setup docker docker-run clean

## run: one command: install pinned deps, run tests, price the sample data, benchmark
run: setup test
	$(PY) -m bondpricer run --out out

setup: $(VENV)/.installed

$(VENV)/.installed: requirements.txt requirements-dev.txt
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --quiet --only-binary=:all: -r requirements-dev.txt
	touch $@

test: setup
	$(PY) -m pytest

bench: setup
	$(PY) -m bondpricer bench --n 100000 --out docs/benchmark-100k.json

## price: your own data, e.g. make price DATA=path/to/dir TRADE_DATE=2026-12-04
DATA ?= data/sample
TRADE_DATE ?= 2026-12-04
price: setup
	$(PY) -m bondpricer price --bonds $(DATA)/bonds.csv --quotes $(DATA)/quotes.csv \
		$(if $(wildcard $(DATA)/curve.csv),--curve $(DATA)/curve.csv) \
		$(if $(wildcard $(DATA)/trades.csv),--trades $(DATA)/trades.csv) \
		$(if $(wildcard $(DATA)/holidays.csv),--holidays $(DATA)/holidays.csv) \
		--trade-date $(TRADE_DATE) --out out

docker:
	docker build -t yubi-bond-pricer .

docker-run: docker
	docker run --rm yubi-bond-pricer

clean:
	rm -rf out .pytest_cache .hypothesis src/*.egg-info
