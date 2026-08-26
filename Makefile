# derived from https://github.com/pydantic/pydantic
.DEFAULT_GOAL := help
sources = src tools
.ONESHELL:

.PHONY: .uv  ## Check that uv is installed
.uv:
	@uv -V || echo 'Please install uv: https://docs.astral.sh/uv/getting-started/installation/'


.PHONY: install  ## Install all dependencies
install: .uv
	uv sync --all-groups

.PHONY: format  ## Auto-format source files with ruff
format: .uv
	uv run ruff check --fix $(sources)
	uv run ruff format $(sources)

.PHONY: lint  ## Lint source files with ruff
lint: .uv
	uv run ruff check $(sources)
	uv run ruff format --check $(sources)

.PHONY: test  ## Run tests with coverage report
test: .uv
	uv run coverage run -m pytest --durations=10
	uv run coverage xml
	uv run coverage html

.PHONY: train  ## Train the model with default configuration
train: .uv
	python -m pipe_material train

.PHONY: train-unet  ## Train UNet model
train-unet: .uv
	python -m pipe_material train model=unet

.PHONY: train-segformer  ## Train SegFormer model
train-segformer: .uv
	python -m pipe_material train model=segformer

.PHONY: analyze-data  ## Analyze dataset statistics
analyze-data: .uv
	python tools/analyze_dataset.py --data-dir data/dataset

.PHONY: help  ## Show this help message
help:
	@grep -E '^\.PHONY: .*##' $(MAKEFILE_LIST) | sed 's/\.PHONY: \([^ ]*\) ##/\1/' | awk '{printf "  %-20s %s\n", $$1, $$2}' | sort

.PHONY: all  ## Run lint and tests
all: lint test

.PHONY: docs  ## Build documentation
docs: .uv
	uv run mkdocs build --strict

.PHONY: docs-serve  ## Serve documentation locally for preview
docs-serve: .uv
	uv run mkdocs serve --strict

.PHONY: clean  ## Clear local caches and build artifacts
clean:
	rm -rf `find . -name __pycache__`
	rm -f `find . -type f -name '*.py[co]'`
	rm -f `find . -type f -name '*~'`
	rm -rf .cache
	rm -rf .pytest_cache
	rm -rf .ruff_cache
	rm -rf htmlcov
	rm -rf *.egg-info
	rm -f .coverage .coverage.*
	rm -rf build dist site
	rm -rf docs/_build
	rm -f coverage.xml

.PHONY: release  ## Bump version, commit, tag and push (BUMP=major|minor|patch)
release: .uv
ifndef BUMP
	$(error BUMP is not set. Usage: make release BUMP=major|minor|patch)
endif
	@echo "Current version: $$(uv version)"
	@uv version --bump $(BUMP)
	@NEW_VERSION=$$(uv version --short)
	@echo "New version: v$$NEW_VERSION"
	@git add pyproject.toml
	@git commit -m "release: version v$$NEW_VERSION"
	@git tag -a "v$$NEW_VERSION" -m "Release v$$NEW_VERSION"
	@git push
	@git push origin tag v$$NEW_VERSION
	@echo "version bumped to $$NEW_VERSION — run 'uv publish' if needed"

.PHONY: help  ## Display this help
help:
	@grep -E \
		'^.PHONY: .*?## .*$$' $(MAKEFILE_LIST) | \
		sort | \
		awk 'BEGIN {FS = ".PHONY: |## "}; {printf "\033[36m%-19s\033[0m %s\n", $$2, $$3}'

run_thor_80:
	srun --ntasks 1 --cpus-per-task 4 --mem=128GB --partition=A100 --gpus=a100:1 -t 36:00:00 --pty bash

run_thor_40:
	srun --ntasks 1 --cpus-per-task 4 --mem=128GB --partition=A100 --gpus=3g.40gb:1 -t 24:00:00 --pty bash

run_thor_20:
	srun --ntasks 1 --cpus-per-task 4 --mem=64GB --partition=A100 --gpus=1g.20gb:1 -t 24:00:00 --pty bash

run_baldur:
	srun --ntasks 1 --cpus-per-task 4 --mem=8GB --partition=RTX --gpus=2080ti:1 -t 24:00:00 --pty bash

start_jup:
	jupyter notebook --no-browser --port 40005 --NotebookApp.allow_origin='*' --NotebookApp.ip='0.0.0.0'

