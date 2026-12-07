PYTHON ?= python3
.PHONY: all check refit

all:
	$(PYTHON) -B build.py

check: all
	$(PYTHON) -B checks/pdf_links.py
	$(PYTHON) -B checks/mechanics.py
	$(PYTHON) -B checks/finite_base.py
	$(PYTHON) -B checks/recorder.py

refit:
	$(PYTHON) -B checks/recorder.py --refit
