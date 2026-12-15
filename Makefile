IMAGE?=prompt-injection-classifier:local

.PHONY: setup lint test serve docker-build

setup:
	uv sync --all-groups
	uv run pre-commit install

lint:
	uv run pre-commit run --all-files

test:
	uv run pytest -v

# Serves on http://localhost:8000, on CPU
serve:
	DEVICE=cpu uv run serve run prompt_injection_classifier.service:deployment

docker-build:
	docker build -t $(IMAGE) .
