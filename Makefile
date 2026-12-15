PY ?= python
CFG ?= configs/default.yaml
OUT ?= paper_artifacts

.PHONY: install models test check generate score baselines validate sample annotate-check nli analyze report prompts release verify all

install:
	$(PY) -m pip install -e ".[coref,dev]"

models:
	$(PY) -m spacy download en_core_web_trf
	$(PY) -m coreferee install en

test:
	$(PY) -m pytest -q

check:
	$(PY) -m chp -c $(CFG) check-data

generate:
	$(PY) -m chp -c $(CFG) generate core
	$(PY) -m chp -c $(CFG) generate homogeneous order
	$(PY) -m chp -c $(CFG) score core
	$(PY) -m chp -c $(CFG) generate injection

score:
	$(PY) -m chp -c $(CFG) score core homogeneous order injection

baselines:
	$(PY) -m chp -c $(CFG) baselines --wiki data/wikipedia.jsonl

validate:
	$(PY) -m chp -c $(CFG) validate-estimator --prevalence 0.09

sample:
	$(PY) -m chp -c $(CFG) sample-transitions --n 200 --min-per-category 15

annotate-check:
	$(PY) -m chp -c $(CFG) validate-transitions data/transition_annotations.jsonl

nli:
	$(PY) -m chp -c $(CFG) nli

analyze:
	$(PY) -m chp -c $(CFG) analyze --tau-sensitivity

report:
	$(PY) -m chp -c $(CFG) --out $(OUT) report

prompts:
	$(PY) -m chp export-prompts --dest prompts

release:
	$(PY) -m chp -c $(CFG) export-release --dest release

verify:
	$(PY) -m chp verify-release --dest release

all:
	$(MAKE) check generate score baselines validate
	$(MAKE) annotate-check nli analyze report release verify
