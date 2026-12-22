.PHONY: setup test clean

VENV := .venv
PYTHON := $(VENV)/bin/python

setup:
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install claude-agent-sdk pytest

test:
	$(PYTHON) -m pytest -q

clean:
	rm -rf $(VENV)
