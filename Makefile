# One-command entry points. Python >= 3.11.
PY ?= .venv/bin/python

.PHONY: setup setup-demo test demo sample-log paper paper-ieee
setup:            ## create venv and install pinned dependencies + package
	python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
setup-demo: setup ## + Streamlit demo dependencies
	.venv/bin/pip install -r requirements-demo.txt
test:             ## run the test suite
	$(PY) -m pytest -q -p no:warnings
demo:             ## launch the Streamlit MVP on http://localhost:8501
	.venv/bin/streamlit run app/streamlit_app.py
sample-log:       ## regenerate the bundled replay log
	$(PY) -c "from erasure.demo import make_sample_log; print(make_sample_log())"
paper:            ## regenerate paper numbers and compile the PDF
	$(PY) -m erasure.viz.paper_numbers --hyp paper/tables/hypotheses.json --real results_archive/real/summary.json --m11 results_archive/m11/throughput/throughput.json --out paper/generated --other-seeds 30
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

paper-ieee:       ## IEEE (TKDE, compsoc) build: main_ieee.pdf (draft, notes shown) + main_ieee_submission.pdf
	$(PY) -m erasure.viz.bib_submission paper/refs.bib paper/refs_submission.bib
	cd paper && latexmk -pdf -interaction=nonstopmode main_ieee.tex && latexmk -pdf -interaction=nonstopmode main_ieee_submission.tex
