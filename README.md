# CMAgent — Multi-Agent Curation Pipeline

**Controller-guided extraction, verification, and normalization of cell type–marker relationships from biomedical evidence sentences.**

![CMAgent web portal: search, source evidence, statistics, and export](docs/figures/web_portal_overview.png)

<sub>CMAgent web portal (from the GIW 2026 poster). The portal is part of the wider project and is **not** included in this repository.</sub>

| | |
| --- | --- |
| **Input** | Evidence sentences (CSV) selected by an upstream classifier, plus PMID metadata |
| **Output** | Standardized cell type–marker records (Cell Ontology ID + NCBI Gene ID) with evidence and provenance, as CSV and SQLite/PostgreSQL |
| **Models** | `gpt-4o-mini` for all downstream agents (default) |
| **Entry point** | `src/pipelines/cellmarker_v2_6_strict/run_pipeline.py` |

## Contents

- [Overview](#overview)
- [Research materials](#research-materials)
- [Scope of this repository](#scope-of-this-repository)
- [Pipeline](#pipeline)
- [Results reported in the papers](#results-reported-in-the-papers)
- [Web portal](#web-portal)
- [Quick start with Docker](#quick-start-with-docker)
- [Input contract](#input-contract)
- [Local execution](#local-execution)
- [Repository layout](#repository-layout)
- [Authorship and reuse](#authorship-and-reuse)

## Overview

Keeping manually curated marker databases such as CellMarker up to date is hard as the literature grows. CMAgent combines LLM-refined evidence-sentence selection with a multi-agent curation stage that extracts relations, verifies risky ones, and maps entities to standard identifiers, so every record stays linked to its supporting sentence and PMID.

This repository implements the **downstream multi-agent curation stage** (relation extraction → selective verification → normalization → persistence).

## Research materials

| Material | File |
| --- | --- |
| KCC 2026 paper | [KCC_2026_paper.pdf](docs/publications/KCC_2026_paper.pdf) |
| Submitted GIW 2026 long abstract | [GIW_2026_long_abstract.pdf](docs/publications/GIW_2026_long_abstract.pdf) |
| GIW 2026 poster | [GIW_poster.pdf](docs/publications/GIW_poster.pdf) |

The long abstract describes *CMAgent: A Multi-Agent System for Automated Cell Type–Marker Curation from Literature*. The KCC paper describes *CMAgent: An LLM-Based Curation Agent for Cell Type–Marker Relationships in Single-Cell RNA-seq Annotation*. These documents cover the wider collaborative work and may describe stages or experiments beyond this code release.

## Scope of this repository

This is the **downstream multi-agent curation component contributed by Myeongkwan Kim** to the collaborative CMAgent project. It starts from evidence sentences supplied by an upstream system.

**Not included:** literature retrieval/ranking, sentence-classifier training and inference, label-refinement code, classifier weights, experimental scripts, ablations, evaluation datasets, generated results, and the web portal. The papers describe the broader system; their inclusion does not imply that every component is implemented here.

**Packaging check:** the Docker image was built and exercised through Compose using synthetic inputs, reference fixtures, and mocked model responses. Checks covered all four agents, risk-gated verification, CSV/SQLite persistence, checkpoint resumption without repeated model calls, and empty-relation handling. Live model quality and the upstream classifier were not evaluated as part of packaging this release.

## Pipeline

![CMAgent pipeline overview showing upstream sentence selection and downstream multi-agent relation curation](docs/figures/giw_overview.png)

[View the original overview (PDF)](docs/figures/giw_overview.pdf)

The figure shows the full collaborative workflow. This repository implements the green section on the right: relation extraction, selective verification, and cell/gene normalization. The label-refinement and sentence-classification stages (left, blue) and the database/web portal front end are outside this release.

| Component | Role |
| --- | --- |
| **Controller** | Prepares work items, coordinates stages, checkpoints decisions, and retries incomplete work. |
| **Extraction Agent** | Extracts specific/broad cell mentions, marker mentions, polarity, confidence, and supporting spans as structured responses. Dictionary hints from the controller guide a zero-shot prompt. |
| **Verification Agent** | Reviews candidates flagged by the risk gate (e.g. indirect or ambiguous wording such as *inhibition*, *recruitment*). Low-risk candidates are kept without another model call. If verification is unavailable, a recorded fail-open policy applies and the work is retried within the configured cycle limit. |
| **Normalization Agents** | For mentions unresolved by local mapping, choose from retrieved Cell Ontology or species-specific NCBI Gene candidates. Validation constrains identifiers to the supplied candidate list. |
| **Persistence** | Stores evidence, PMID, source mentions, and provenance next to standardized identifiers. Positive, negative, and uncertain relations are retained. |

Defaults enable dictionary hints, selective verification, and normalization agents with `gpt-4o-mini`. No few-shot examples or gold labels are required. The entry-point directory uses relative symlinks to the canonical source files.

**Example** — *"Astrocyte cells expressed GFAP"* → `astrocyte (CL:0000127)` – `GFAP (NCBI Gene 2670)`.

## Results reported in the papers

> These numbers come from the attached papers and poster, which cover the wider collaborative system. This repository does not include the evaluation code or data, and does not claim to reproduce them.

**Evidence-sentence selection** (top-10 ranking on 57 unseen papers): the refined BioMedBERT ensemble reaches P@10 = 0.84, versus 0.55 for the MarkerGeneBERT spaCy baseline. Label refinement raised sentence-classification F1 from 0.43 to 0.69.

![Top-10 evidence-sentence ranking performance across models](docs/figures/evidence_sentence_ranking.png)

**Multi-agent relation curation** (376 human-labeled sentences):

| Method | F1 | ΔF1 |
| --- | --- | --- |
| **CMAgent** | **0.52** | – |
| w/o Dictionary Hint | 0.49 | −0.03 |
| w/o Verification Agent | 0.51 | −0.01 |
| w/o Normalization Agent | 0.51 | −0.01 |

| Method (string-level matching, pre-normalization) | Precision | Recall | F1 |
| --- | --- | --- | --- |
| **CMAgent** | **0.36** | **0.61** | **0.46** |
| MarkerGeneBERT NER | 0.29 | 0.44 | 0.35 |

Selective verification reduced false positives by 5.96% without recall loss, and normalization recovered 7.26% of unmapped cell mentions and 52.94% of gene mentions. Evaluation is limited by the PMID-specific coverage of the CellMarker reference.

## Web portal

The curated records are exposed through a searchable web portal in the full CMAgent system (shown in the poster). Only the database support modules in `webapp/backend/` are included here, since ingestion imports them.

| | |
| --- | --- |
| ![Search and filtering](docs/figures/web_portal_1_search.png) | ![Relation source from literature](docs/figures/web_portal_2_evidence.png) |
| **Flexible multi-parameter search & filtering** | **Relation source from literature** |
| ![Statistical distribution and summary](docs/figures/web_portal_3_statistics.png) | ![Customizable data export](docs/figures/web_portal_4_export.png) |
| **Statistical distribution & summary** | **Customizable data export** |

## Quick start with Docker

Requirements: Docker Engine with the Compose plugin, an OpenAI API key, and the external reference resources described in [Reference resources](docs/REFERENCE_RESOURCES.md). Classifier models are not required. Dependencies use compatible version ranges rather than a frozen lock.

1. Clone the repository and create the local configuration:

   ```bash
   git clone https://github.com/thingphan/CMAgent-multi-agent.git
   cd CMAgent-multi-agent
   cp .env.example .env
   mkdir -p inputs outputs resources
   export CMAGENT_UID="$(id -u)" CMAGENT_GID="$(id -g)"
   ```

2. Put your API key in `.env`. Set `CMAGENT_INPUT_DIR` to the upstream output directory and `CMAGENT_RESOURCES_DIR` to the reference-resource directory. Both input files must be complete before the job starts:

   ```text
   <upstream-output>/
   ├── input_sentences.csv
   └── pmid_metadata.csv
   ```

3. Build and run:

   ```bash
   docker compose build pipeline
   docker compose run --rm pipeline
   ```

Input and reference directories are mounted read-only. All artifacts go to the configured output directory:

```text
outputs/
├── runs/<run-name>/
│   ├── controller_manifest.json
│   ├── extraction/
│   └── mapping/cell_gene_agent.csv
├── cell_marker_database.csv
└── cell_marker.db
```

The image is a one-shot CLI job: run it after the upstream process finishes, e.g. `your-upstream-command && docker compose run --rm pipeline`. It does not poll or start the classifier. Reuse the same run name to resume the same inputs and configuration; choose a new name when either changes.

For different upstream filenames, pass the full command:

```bash
docker compose run --rm pipeline \
  --input /inputs/selected_sentences.csv \
  --metadata /inputs/metadata.csv \
  --database-output /outputs/cell_marker_database.csv \
  --run-name batch_001
```

Inspect the hand-off without calling models:

```bash
docker compose run --rm pipeline --help
docker compose run --rm pipeline \
  --input /inputs/input_sentences.csv --run-name check --dry-run
```

`--dry-run` checks the wrapper's input/entry-point paths and prints the controller command; it does not validate all resources or execute stages. See [Upstream integration](docs/UPSTREAM_INTEGRATION.md) for the CSV contract and Compose-to-Compose wiring.

## Input contract

`input_sentences.csv`

| Column | Meaning |
| --- | --- |
| `row_id` | Unique integer sentence ID, stable across retries |
| `PMID` | Source PubMed identifier |
| `sentence` | Evidence sentence to curate |

`pmid_metadata.csv`

| Column | Meaning |
| --- | --- |
| `PMID` | Identifier matching the sentence file |
| `Species` | Species context; the gene candidate retriever supports `Human` and `Mouse` |
| `Tissue` | Tissue context, or empty when unavailable |

Multiple sentence rows may share a PMID. Conflicting metadata rows for a PMID are rejected. Metadata is optional at the CLI level, but species is needed for reliable species-specific gene mapping. An optional `pseudo_label` column is supported: if present, only `POS` rows are processed. Prefer exporting only selected sentences with the three required columns.

## Local execution

Python 3.12 is used by the Docker image. From the repository root:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
mkdir -p data/processed
export CMAGENT_RESOURCES_DIR="$PWD/resources"
# Export OPENAI_API_KEY or set it in the repository .env.
python src/pipelines/cellmarker_v2_6_strict/run_pipeline.py \
  --input /path/to/input_sentences.csv \
  --metadata /path/to/pmid_metadata.csv \
  --database-output data/processed/cell_marker_database.csv \
  --run-name my_run
```

Local runs default to `results/full/runs/<run-name>/` and SQLite at `data/processed/cell_marker.db`. `CMAGENT_RUNS_DIR` overrides the run-artifact root; `DATABASE_URL` or `--database-url` selects a relational destination such as PostgreSQL.

The canonical CSV stores rows with both CL and NCBI Gene IDs; relational ingestion additionally requires a species taxonomy ID. Unmapped candidates remain inspectable in run artifacts. A run with no extracted relations writes empty artifacts and returns without updating databases.

## Repository layout

```text
src/extraction/       Structured relation extraction and dictionary hints
src/verification/     Risk-gated relation verification
src/mapping/          Local mapping, candidate normalization, cache rebuilding
src/orchestration/    Controller, work items, deduplication, persistence
src/pipelines/        Supported entry point and agent links
webapp/backend/       Minimal relational database models and schema support
data/mapping/         Runtime alias configuration (not evaluation labels)
docs/                 Integration/resource docs, figures, and research PDFs
```

Raw literature, reference-cache snapshots, credentials, model weights, input corpora, databases, and generated run artifacts are not bundled. Prepare the external resources before a full run. Model-backed results depend on the supplied inputs, reference resources, and model responses; attaching the papers is not a claim that this release reproduces every reported experiment.

## Authorship and reuse

This is a research portfolio snapshot, not a packaged software release, shared for research visibility and discussion. Please contact the repository owner before reusing the code or reproducing institutional-access collection workflows.
