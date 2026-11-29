<div align="center">

# CMAgent

### Multi-Agent Curation of Cell Type–Marker Relationships from Literature

*Controller-guided extraction · risk-gated verification · ontology normalization*

<p>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="Docker Compose" src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white">
  <img alt="gpt-4o-mini agents" src="https://img.shields.io/badge/Agents-gpt--4o--mini-412991?logo=openai&logoColor=white">
  <img alt="KCC 2026" src="https://img.shields.io/badge/KCC-2026-0A66C2">
  <img alt="GIW 2026" src="https://img.shields.io/badge/GIW-2026-1B8A5A">
  <img alt="Research snapshot" src="https://img.shields.io/badge/status-research%20snapshot-lightgrey">
</p>

<p>
  <a href="#papers--presentations"><b>Papers & Presentations</b></a> ·
  <a href="#pipeline"><b>Pipeline</b></a> ·
  <a href="#results-reported-in-the-papers"><b>Results</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a>
</p>

<img src="docs/figures/web_portal_overview.png" alt="CMAgent web portal: search, source evidence, statistics, and export" width="100%">

<sub>CMAgent web portal (from the GIW 2026 poster) — part of the wider project, <b>not</b> included in this repository.</sub>

</div>

<br>

## At a glance

<table>
<tr>
<td width="25%" align="center"><b>Input</b><br><br>Evidence sentences (CSV) from an upstream classifier + PMID metadata</td>
<td width="25%" align="center"><b>Agents</b><br><br>Extraction · Verification · Cell & Gene Normalization, coordinated by a Controller</td>
<td width="25%" align="center"><b>Standards</b><br><br>Cell Ontology (CL) IDs and NCBI Gene IDs, Human & Mouse</td>
<td width="25%" align="center"><b>Output</b><br><br>CSV + SQLite/PostgreSQL records with evidence and provenance</td>
</tr>
</table>

<div align="center">

| F1 | Recall | P@10 | Ablation |
| :---: | :---: | :---: | :---: |
| **0.52** on 376 labeled sentences | **0.61** vs 0.44 (MarkerGeneBERT) | **0.84** evidence-sentence ranking | every component removed → F1 drops |

<sub>Numbers are reported in the attached papers for the wider collaborative system — see <a href="#results-reported-in-the-papers">details and caveats</a>.</sub>

</div>

## Contents

[Papers & Presentations](#papers--presentations) · [Scope](#scope-of-this-repository) · [Pipeline](#pipeline) · [Results](#results-reported-in-the-papers) · [Web portal](#web-portal) · [Quick start](#quick-start) · [Input contract](#input-contract) · [Local run](#local-execution) · [Layout](#repository-layout) · [Reuse](#authorship-and-reuse)

---

## Papers & Presentations

<table>
<tr>
<td width="130" valign="top"><a href="docs/publications/GIW_poster.pdf"><img src="docs/figures/thumb_giw_poster.png" alt="GIW 2026 poster" width="120"></a></td>
<td valign="top">
<b>CMAgent: A Multi-Agent System for Automated Cell Type–Marker Curation from Literature</b><br>
<b>Myeongkwan Kim</b>, Donghoo Kim, Jiyeong Shin, Minsik Oh<br>
<i>BIOINFO/GIW ISCB-Asia 2026</i> &middot; Nov 2026<br>
<sub><code>Poster</code> &nbsp; <code>International</code></sub><br>
<a href="docs/publications/GIW_2026_long_abstract.pdf">Long abstract</a> &middot; <a href="docs/publications/GIW_poster.pdf">Poster</a> &middot; <a href="#quick-start">Code</a>
</td>
</tr>
<tr>
<td width="130" valign="top"><a href="docs/publications/KCC_2026_paper.pdf"><img src="docs/figures/thumb_kcc_paper.png" alt="KCC 2026 paper" width="120"></a></td>
<td valign="top">
<b>CMAgent: An LLM-Based Curation Agent for Cell Type–Marker Relationships in Single-Cell RNA-seq Annotation</b><br>
Donghoo Kim*, <b>Myeongkwan Kim</b>*, Jiyeong Shin, Minsik Oh &nbsp;<sub>*equal contribution</sub><br>
<i>Korea Computer Congress (KCC) 2026</i> &middot; Jun 2026 &middot; oral, presented by Donghoo Kim<br>
<sub><code>Oral</code> &nbsp; <code>Co-first author</code></sub><br>
<a href="docs/publications/KCC_2026_paper.pdf">Paper</a> &middot; <a href="#quick-start">Code</a>
</td>
</tr>
</table>

The papers and poster cover the wider collaborative system and may describe stages or experiments beyond this code release; see [Scope](#scope-of-this-repository).

## Scope of this repository

This is the **downstream multi-agent curation component contributed by Myeongkwan Kim** to the collaborative CMAgent project. It starts from evidence sentences supplied by an upstream system.

|  Included |  Not included |
| --- | --- |
| Relation extraction | Literature retrieval / ranking |
| Risk-gated verification | Classifier training, inference, weights |
| Cell & gene normalization | Label-refinement code |
| CSV / SQLite / PostgreSQL persistence | Experiment scripts, ablations, evaluation data, generated results |
| Docker one-shot job | Web portal front end |


> [!NOTE]
> **Packaging check.** The Docker image was built and exercised through Compose using synthetic inputs, reference fixtures, and mocked model responses. Checks covered all four agents, risk-gated verification, CSV/SQLite persistence, checkpoint resumption without repeated model calls, and empty-relation handling. Live model quality and the upstream classifier were not evaluated as part of packaging this release.

## Pipeline

<div align="center">
<img src="docs/figures/giw_overview.png" alt="CMAgent pipeline overview showing upstream sentence selection and downstream multi-agent relation curation" width="100%">

<sub><a href="docs/figures/giw_overview.pdf">View the original overview (PDF)</a></sub>
</div>

The figure shows the full collaborative workflow. This repository implements the **green box on the right**; the blue label-refinement stage and the database/web portal are outside this release.

| Component | What it does |
| --- | --- |
| **Controller** | Prepares work items, coordinates stages, checkpoints decisions, retries incomplete work. |
| **Extraction Agent** | Extracts specific/broad cell mentions, marker mentions, polarity, confidence, and supporting spans as structured responses, guided by dictionary hints and a zero-shot prompt. |
| **Risk Gate + Verification Agent** | Flags risky or ambiguous wording (e.g. *inhibition*, *recruitment*) and sends only those candidates to verification; low-risk ones skip the extra model call. If verification is unavailable, a recorded fail-open policy applies and the work is retried within the cycle limit. |
| **Normalization Agents** | For mentions local mapping cannot resolve, pick from retrieved Cell Ontology or species-specific NCBI Gene candidates. Output is constrained to the supplied candidate list. |
| **Persistence** | Stores evidence, PMID, source mentions, and provenance beside standardized IDs. Positive, negative, and uncertain relations are all kept. |

> **Example** — *"Astrocyte cells expressed GFAP."* → `astrocyte` (CL:0000127) ⇄ `GFAP` (NCBI Gene 2670)

Defaults enable dictionary hints, selective verification, and normalization agents with `gpt-4o-mini`. No few-shot examples or gold labels are needed. The supported entry point is `src/pipelines/cellmarker_v2_6_strict/run_pipeline.py`; its directory uses relative symlinks to the canonical sources.

## Results reported in the papers

> [!IMPORTANT]
> These numbers come from the attached papers and poster, which cover the wider collaborative system. This repository does not include the evaluation code or data and does not claim to reproduce them.

### Evidence-sentence selection

Top-10 ranking on 57 unseen papers. LLM-based label refinement raised sentence-classification F1 from **0.43 → 0.69**, and the refined BioMedBERT ensemble reaches **P@10 = 0.84** (MarkerGeneBERT spaCy baseline: 0.55).

<div align="center">
<img src="docs/figures/evidence_sentence_ranking.png" alt="Top-10 evidence-sentence ranking performance across models" width="85%">
</div>

### Multi-agent relation curation

Evaluated on 376 human-labeled sentences.

<table>
<tr>
<td valign="top">

**Ablation**

| Method | F1 | ΔF1 |
| --- | :---: | :---: |
| **CMAgent** | **0.52** | – |
| w/o Dictionary Hint | 0.49 | −0.03 |
| w/o Verification Agent | 0.51 | −0.01 |
| w/o Normalization Agent | 0.51 | −0.01 |

</td>
<td valign="top">

**vs. baseline** (string-level, pre-normalization)

| Method | P | R | F1 |
| --- | :---: | :---: | :---: |
| **CMAgent** | **0.36** | **0.61** | **0.46** |
| MarkerGeneBERT NER | 0.29 | 0.44 | 0.35 |

</td>
</tr>
</table>

- Selective verification reduced false positives by **5.96%** without recall loss.
- Normalization recovered **7.26%** of unmapped cell mentions and **52.94%** of gene mentions.
- Evaluation is limited by the PMID-specific coverage of the CellMarker reference.

## Web portal

In the full CMAgent system, curated records are served through a searchable portal. Only the database support modules in `webapp/backend/` are included here, because ingestion imports them.

<table>
<tr>
<td width="50%"><img src="docs/figures/web_portal_1_search.png" alt="Search and filtering"><br><sub><b>Flexible multi-parameter search & filtering</b></sub></td>
<td width="50%"><img src="docs/figures/web_portal_2_evidence.png" alt="Relation source from literature"><br><sub><b>Relation source from literature</b></sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/figures/web_portal_3_statistics.png" alt="Statistical distribution and summary"><br><sub><b>Statistical distribution & summary</b></sub></td>
<td width="50%"><img src="docs/figures/web_portal_4_export.png" alt="Customizable data export"><br><sub><b>Customizable data export</b></sub></td>
</tr>
</table>

## Quick start

**Requirements:** Docker Engine with the Compose plugin, an OpenAI API key, and the external resources described in [Reference resources](docs/REFERENCE_RESOURCES.md). No classifier models are needed. Dependencies use compatible version ranges rather than a frozen lock.

**1 · Clone and configure**

```bash
git clone https://github.com/thingphan/CMAgent-multi-agent.git
cd CMAgent-multi-agent
cp .env.example .env
mkdir -p inputs outputs resources
export CMAGENT_UID="$(id -u)" CMAGENT_GID="$(id -g)"
```

**2 · Point to your data** — put your API key in `.env`, set `CMAGENT_INPUT_DIR` to the upstream output directory and `CMAGENT_RESOURCES_DIR` to the reference resources. Both input files must be complete before the job starts:

```text
<upstream-output>/
├── input_sentences.csv
└── pmid_metadata.csv
```

**3 · Build and run**

```bash
docker compose build pipeline
docker compose run --rm pipeline
```

Inputs and references are mounted read-only. Everything is written to the output directory:

```text
outputs/
├── runs/<run-name>/
│   ├── controller_manifest.json
│   ├── extraction/
│   └── mapping/cell_gene_agent.csv
├── cell_marker_database.csv
└── cell_marker.db
```

The image is a **one-shot CLI job**: run it after the upstream process finishes, e.g. `your-upstream-command && docker compose run --rm pipeline`. It does not poll or start the classifier. Reuse a run name to resume the same inputs and configuration; pick a new name when either changes.

<details>
<summary><b>Custom filenames and dry run</b></summary>

<br>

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

</details>

## Input contract

<table>
<tr>
<td valign="top">

**`input_sentences.csv`**

| Column | Meaning |
| --- | --- |
| `row_id` | Unique integer ID, stable across retries |
| `PMID` | Source PubMed ID |
| `sentence` | Evidence sentence |

</td>
<td valign="top">

**`pmid_metadata.csv`**

| Column | Meaning |
| --- | --- |
| `PMID` | Matches the sentence file |
| `Species` | `Human` or `Mouse` |
| `Tissue` | Tissue, or empty |

</td>
</tr>
</table>

Multiple sentences may share a PMID; conflicting metadata for a PMID is rejected. Metadata is optional at the CLI level, but species is needed for reliable gene mapping. An optional `pseudo_label` column is supported — if present, only `POS` rows are processed. Prefer exporting only selected sentences with the three required columns.

## Local execution

<details>
<summary><b>Run without Docker (Python 3.12)</b></summary>

<br>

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

</details>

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

Raw literature, reference-cache snapshots, credentials, model weights, input corpora, databases, and generated run artifacts are not bundled — prepare the external resources before a full run. Model-backed results depend on the supplied inputs, reference resources, and model responses; attaching the papers is not a claim that this release reproduces every reported experiment.

## Authorship and reuse

This is a research portfolio snapshot, not a packaged software release, shared for research visibility and discussion. Please contact the repository owner before reusing the code or reproducing institutional-access collection workflows.
