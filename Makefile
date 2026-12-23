PY := .venv/bin/python
MK := data/meta-kaggle
RULES := build/rules
GOLD := layers/gold.db
BUILD := --meta-kaggle $(MK) --texts data --state-dir data --rules-dir $(RULES) --no-embeddings

.PHONY: setup page db insights-public test lint

setup:  ## .venv with the package and its test tools (needs uv)
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev]"

page:  ## the published page on http://127.0.0.1:8765 in seconds (copied from gh-pages), with the LLM options
	$(PY) -m kaggle_atlas page

db:  ## download Meta Kaggle, save the write-ups' texts, read them by rules, build build/recommender.db
	$(PY) -m kaggle_atlas download --meta-kaggle $(MK)
	$(PY) -m kaggle_atlas build-db --out build/stage.db --meta-kaggle $(MK) --no-gold --no-embeddings --reports build/reports/stage
	$(PY) -m kaggle_atlas texts --db build/stage.db --meta-kaggle $(MK) --state-dir data
	$(PY) -m kaggle_atlas rules-read --texts data --state-dir $(RULES) --every
	$(PY) -m kaggle_atlas build-db --out build/recommender.db $(BUILD) --gold-layer $(GOLD)
	$(PY) -m kaggle_atlas build-db --out build/recommender.no-gold.db $(BUILD) --no-gold --reports build/reports/no-gold

insights-public:  ## write build/insights.public.html from build/recommender.db
	$(PY) -m kaggle_atlas insights --public

test:  ## the tests, on made-up fixtures
	$(PY) -m pytest -q

lint:
	.venv/bin/ruff check src tests
