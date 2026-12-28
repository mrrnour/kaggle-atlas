# Kaggle Solution Atlas

[![tests](https://github.com/mrrnour/kaggle-atlas/actions/workflows/tests.yml/badge.svg)](https://github.com/mrrnour/kaggle-atlas/actions/workflows/tests.yml)

A map of how Kaggle competitions were won: Meta Kaggle's competitions and the solutions their winners wrote up,
cleaned, tagged in one vocabulary and searchable. Describe a problem, find the competitions most like it, and read
how their winners solved them.

![What winners combine and what features they make: a caption steps through the findings, each lighting its part of the chart](assets/ensembles.gif)

At the variant level, over 4,471 ranked solutions, the more models a solution combined, the more often it
finished within the top 1% of its field: 48% with one model, 52% with two, 56% with three, 62% with four.
LightGBM + XGBoost is the strongest combination run 20 times or more, at 67% of 50 solutions. Feature engineering
climbs the same way: 46% naming no technique, 52% one, 56% two, 65% three or more, with frequency encoding (73%)
and target encoding (69%) leading.

- **Live demo, no install: <https://mrrnour.github.io/kaggle-atlas/>.** It reads your words into tags by rules.
- **Full version: clone this repo, then `make setup` and `make page`.** The same page on your computer in seconds,
  where an LLM can also read your words: Claude with a key file you pick, or Ollama on your computer with no setup.

> [!IMPORTANT]
> **The LLM does not work in the live demo: it reads by rules only.** The demo never asks for an API key or your
> Ollama address. LLM reading works only in the page that `make page` serves on your own computer.

| | |
|---|---|
| Solutions | 6,229 |
| Competitions with a solution | 616 |
| Years | 2010 to 2026 |
| Domains, tasks | 23, 13 |
| Built from | Meta Kaggle (Apache 2.0) of 15 Dec 2026 |

## What it holds

- **Meta Kaggle's facts**: competitions, teams, ranks, private scores, write-up links, metrics, data sizes.
- **The atlas's own layers**: write-ups read by fixed rules into steps (ETL, features, ML algorithm, validation,
  ensemble, output), each step with a quote of at most 160 characters and its link; Kaggle's tags and the write-ups'
  terms mapped to one vocabulary (domain, task, kind of data, model family, ML algorithm, variant); swapped byte
  counts fixed; code links checked.
- **Not held**: competition data or anything read from it, full write-up texts, code copied from a repo.

## Build it yourself

Needs git, Python 3.12 with [uv](https://docs.astral.sh/uv/), a Kaggle API token (`KAGGLE_API_TOKEN`, or
`~/.kaggle/kaggle.json`) and about 6 GB of free disk (Meta Kaggle is 5.3 GB).

```sh
git clone https://github.com/mrrnour/kaggle-atlas.git
cd kaggle-atlas
make setup            # .venv with the package
make page             # the published page on http://127.0.0.1:8765, with the LLM options (no download)
make db               # downloads Meta Kaggle, reads the write-ups, builds build/recommender.db
make insights-public  # writes build/insights.public.html
make test             # the tests, on made-up fixtures
```

Open `build/insights.public.html` in a browser: it is one file and needs no server.

## Contribution

Fixes and better rules are welcome.

1. Fork the repo and make a branch.
2. Run `make setup`, then make your change.
3. Check it with `make test` and `make lint`.
4. Open a pull request that says what changed and why. Name the competition when the change is about one.

**What to contribute:**

- **Rules that are missing or wrong**, in `catalog/tags.yml`: the one file behind both the tags and the steps
  read out of a write-up. Tags come from Meta Kaggle only, so a rule may not invent one.
- **Terms mapped to the wrong word** in the vocabulary, in `catalog/normalize.yml`.
- **Feature families and ensemble kinds**, in `catalog/feature_families.yml` and `catalog/ensembles.yml`.
- **A write-up read wrong**: the competition, the link, the step, and what the step should say instead.
- **Bugs in the page**: what you clicked and what you saw.

Write a test for each change. The tests run on made-up fixtures, so they need no download. Never commit
`data/`, `build/` or your Kaggle token.

Questions: open an issue on GitHub.

Thanks to Kaggle for Meta Kaggle, and to every competitor who wrote up how they won.

## Licence and credit

The code is under the MIT licence ([LICENSE](LICENSE)). The data comes from
[Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle) by Kaggle, under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0); [NOTICE](NOTICE) says what was changed. A
write-up's words stay its author's: the page quotes at most 160 characters of one, with its link.

Not affiliated with or endorsed by Kaggle. "Kaggle" is a registered US trademark (No. 4362803).

Made by Reza Nourzadeh. Contact: reza.nourzadeh@gmail.com · GitHub [mrrnour](https://github.com/mrrnour)
