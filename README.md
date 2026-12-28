# Tech Atlas — Technology Knowledge Platform

A data and NLP pipeline that turns millions of encyclopedia records into a curated, searchable technology catalogue in English and Spanish. The pipeline identifies relevant technological concepts at scale by filtering candidates before running more computationally intensive NLP models.

The system combines a lightweight text classifier, a fine-tuned DeBERTa model, structured knowledge-graph features, and editorial review. Its catalogue is published as a bilingual static site with deterministic routing across Cloudflare Workers.

## Historical build results

| Measurement | Recorded build |
|---|---:|
| Article records processed | 6,804,773 |
| Passed inexpensive initial filter | 1,368,653 |
| DeBERTa fine-tuning examples | 5,699 |
| Concepts selected for bilingual publication | 100,690 |
| Generated pages checked | 204,785 |
| Broken internal links in that site check | 0 |
| Static article shards | 14 Workers |

The final catalogue combines model-selected records with editorial review and recovery of important concepts.

## Product preview

The catalogue organizes over 100,000 concepts by area, discipline and topic, with an English/Spanish language switch and search.

![Tech Atlas homepage with catalogue of technology disciplines and concept counts](docs/screenshots/catalogue-home.png)

Within each topic, readers can browse essential concepts, an extended selection, or the complete list.

![Natural language and generative AI topic with the Essentials filter selected](docs/screenshots/nlp-essentials.png)

Screenshots from the rendered project. [Screenshot source credits](docs/screenshots/attribution.md).

## Architecture

```mermaid
flowchart TD
    A[Wikipedia snapshots] --> B[Extract leads and headings]
    B --> C[TF-IDF + logistic regression]
    C --> D[Candidate records]
    D --> E[Embeddings and Wikidata features]
    D --> F[Fine-tuned DeBERTa]
    E --> G[Feature model and ensemble scores]
    F --> G
    G --> H[Thresholds and editorial review]
    H --> I[English / Spanish catalogue]
    I --> J[Incremental static build]
    J --> K[Front Worker]
    K --> L[14 article asset Workers]
```

### Engineering decisions

- **Cost vs. quality:** the first-stage model filters about 80% of the input before richer NLP features are computed. The second stage combines semantic embeddings, text, Wikidata properties and linking signals with DeBERTa predictions.
- **Evaluation:** the later DeBERTa model was fine-tuned on 5,699 labeled records with weighted cross-entropy, AdamW, warmup/decay and gradient clipping. The threshold selection used a separate judged evaluation set (1,106 usable examples). The final ensemble cutoff targeting 90% precision retained 75.6% of the positive judgments on that sample; the production export distinguished accepted, reserve and rejected records.
- **Publishing:** pages are rendered in both languages. The article identifier determines the asset Worker via FNV-1a hashing, independent of language. Deployment tracks per-Worker file digests to update only changed shards; the 14 shards are served behind a front Worker.
- **Quality control:** an automated site scan checked internal links and bilingual coverage after generation.

## Run the example

Run article extraction, candidate filtering and deterministic asset routing locally with a synthetic dataset. The example runs on a CPU and requires no cloud setup.

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m atlas_demo.demo
python -m unittest discover -s tests -v
```

The example prints each record’s title, relevance score, first-pass selection decision and deployment shard. See [example output](examples/demo-output.txt). The optional [training module](atlas_demo/training.py) exposes the adapted fine-tuning routine for supplied labeled records; its dependencies are in `requirements-training.txt`. To fine-tune with your own labeled records, install the optional dependencies and call the function from Python (labels must be 0 or 1):

```python
# After python -m pip install -r requirements-training.txt
from atlas_demo.training import train_deberta
import json

# JSON rows: [title, lead, binary_label]
with open("labeled_records.json") as file:
    rows = json.load(file)
train_deberta(rows, "output/deberta")
```

The training command downloads the base model on first use and fine-tunes it on the supplied data.

## Code map

- `atlas_demo/extract.py` — article lead and heading extraction routines, adapted to omit heading edit controls.
- `atlas_demo/classification.py` — portable candidate-filter implementation, adapted from the production pipeline to work on in-memory records.
- `atlas_demo/training.py` — adapted DeBERTa training loop, separating data input from the catalogue storage.
- `atlas_demo/routing.py` — original deterministic shard-routing routine.
- `tests/` — extraction, candidate filtering, routing and transformer-input checks.

## Sources and attribution

Data sources: [Wikipedia](https://www.wikipedia.org/) (text generally available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) and [Wikidata](https://www.wikidata.org/) ([CC0](https://creativecommons.org/publicdomain/zero/1.0/) structured data). The runnable example uses independently authored synthetic text. Fine-tuning uses Microsoft’s [DeBERTa-v3-small](https://huggingface.co/microsoft/deberta-v3-small).
