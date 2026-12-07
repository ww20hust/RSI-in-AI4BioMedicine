.PHONY: install test lint doctor fetch evolve clean

install:
	python -m pip install -e ".[data,dev]"
	pip install "rdkit==2025.3.5" biopython

test:
	python -m pytest tests/ -q

lint:
	ruff check rsi_bio tests

doctor:
	python -m rsi_bio.cli doctor

fetch:
	python -m rsi_bio.cli fetch --all

# Two small but real runs; each finishes in minutes on a laptop.
evolve:
	python -m rsi_bio.cli evolve --suite offline_core --generations 20 --run-dir runs/offline
	python -m rsi_bio.cli evolve --suite admet_core --generations 30 --run-dir runs/admet

clean:
	rm -rf runs/smoke data/cache/features
