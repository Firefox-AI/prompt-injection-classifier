IMAGE?=prompt-injection-classifier:local

.PHONY: setup lint test serve docker-build docs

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

# API docs for GitHub Pages: https://firefox-ai.github.io/prompt-injection-classifier/
docs:
	uv run python -c "from prompt_injection_classifier.service import app; import json; json.dump(app.openapi(), open('openapi.json', 'w'), indent=2)" && \
	npx --yes -p @redocly/cli@2.5.0 -p styled-components@6.4.3 redocly build-docs openapi.json -o docs/index.html && \
	rm -f openapi.json
