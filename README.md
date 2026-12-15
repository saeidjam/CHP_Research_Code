# CHP: Claim-Level Hallucination Propagation in Multi-Agent LLM Systems

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

Sequential multi-agent large language model (LLM) systems can correct factual errors introduced by earlier agents, but they can also preserve, amplify, or introduce new errors. Evaluating only the final response obscures these intermediate dynamics.

This repository provides the research implementation for investigating hallucination propagation at the level of individual factual claims across sequential agent interactions. It combines atomic claim extraction, reference-grounded severity estimation, semantic claim alignment, and transition analysis to characterize how factual information evolves throughout an agent cascade.

## Key capabilities

- **Claim-level evaluation:** Extract atomic claims and assess factual support using reference evidence and an LLM-based judge.
- **Error propagation analysis:** Align claims across adjacent agent outputs and classify their transitions into ten defined categories, covering correction, preservation, amplification, and other changes.
- **Factual accounting:** Quantify factual recovery, error persistence, claim loss, and net factual balance (FRR, EPR, CLR, NFB).
- **Accuracy and severity decomposition:** Separate changes in evidence coverage and verifiable accuracy, and decompose changes in hallucination severity.
- **Controlled experiments:** Configure model order, homogeneous cascades, and error injection; compare against chain-of-thought, Self-Refine, and retrieval-augmented generation baselines.
- **Statistical validation:** Support grouped nested cross-validation, calibration assessment, cluster bootstrap intervals, sensitivity analyses, and statistical comparisons.
- **Research artifacts:** Export claim logs, transition records, analysis outputs, figures, and LaTeX tables, with artifact-integrity checks.

## Analysis workflow

```mermaid
flowchart TD
    A[Research tasks and reference evidence] --> B[Sequential agent outputs]
    B --> C[Atomic claim extraction]
    C --> D[Evidence grounding and severity estimation]
    D --> E[Cross-stage claim alignment]
    E --> F[Claim transition classification]
    F --> G[Factual ledger and decomposition]
    G --> H[Statistical analysis and reporting]
```

**Release scope:** This anonymous, code-only release contains the implementation, configurations, prompts, annotation guidelines, and tests. Original empirical data and human annotations are not included. No demonstration-data generator or mock LLM backend is distributed in this edition.

## Repository layout

| Path | Paper section |
|---|---|
| `chp/cascade.py` | Sequential generation, run sets, error injection (III-B, IV-B) |
| `chp/extraction.py` | Atomic claim extraction and the five deterministic post-processing operations (III-D) |
| `chp/estimator.py` | Grounding $s_j$, error activation $\psi_j$, rule score $b_j$, judge $\theta_j$ and $q_j$, adaptive fusion $h_j$, coverage gate (III-E) |
| `chp/alignment.py` | Hungarian alignment, transition rules, introduced claims, flow-balance audit (III-F2) |
| `chp/metrics.py` | $\rho_i$, $\Gamma$, $\alpha_L$, factual ledger, Kitagawa and severity decompositions (III-F1, III-F3, III-F4) |
| `chp/validation.py` | Grouped nested CV, isotonic recalibration, ECE, Brier, AUPRC, DeLong test, cluster bootstrap, IPW confusion matrix, misclassification adjustment, cross-fitted $\tau_m$ (IV-D, V-A, V-E) |
| `chp/stats.py` | Wilcoxon with rank-biserial $r$, Friedman with Kendall's $W$, Kruskal–Wallis with $\eta^2_H$, Dunn, Holm, Wilson and cluster-robust intervals, mixed-effects model (IV-F) |
| `chp/baselines.py` | CoT, Self-Refine (1 and 2 rounds), BM25 + dense-rerank RAG (IV-E) |
| `chp/analysis.py` | Analysis routines for Section V |
| `chp/report/` | LaTeX table and figure generation |
| `chp/artifacts.py` | Export and verification of the replication package |
| `configs/default.yaml` | All models, decoding settings, estimator parameters (Table IV) and run sets (Table III) |

## Release status

This repository distributes the implementation, configuration, prompts, annotation protocols and tests. The original empirical observations and human annotations are not included in this code-only release. The earlier demonstration generator and its dependent integration tests have been excluded from this code-only edition; no demonstration results are included. Reproduction of the manuscript requires the original experimental artifacts or a new, independently documented experiment.

## Installation

```bash
# Open a terminal in the extracted repository root.
python -m venv .venv && source .venv/bin/activate
make install
make models
make test
```

## API keys

```bash
export OPENAI_API_KEY=...
export DEEPSEEK_API_KEY=...
export TOGETHER_API_KEY=...
```

Each model in `configs/default.yaml` has a `provider` (`openai`, `deepseek`, `together`, `deepinfra`, `fireworks`, `openrouter`, `vllm`) and an optional `base_url` and `api_key_env`. Every request records the model identifier and system fingerprint returned by the provider.

## Data

Place the following files in `data/` (JSON Lines):

| File | Fields |
|---|---|
| `tasks.jsonl` | `id`, `domain`, `question` |
| `reference_facts.jsonl` | `id`, `domain`, `text` |
| `error_exemplars.jsonl` | `id`, `domain`, `text`, `form` ∈ {`fabricated_entity`, `unsupported_relation`, `temporal_inconsistency`, `logical_contradiction`} |
| `validation_claims.jsonl` | `id`, `question`, `domain`, `source_model`, `claim`, `response`, `human_category` (1–5), `annotator_1`, `annotator_2` |
| `transition_annotations.jsonl` | output of `make sample` with the `manual` field filled in |
| `wikipedia.jsonl` | `title`, `text` (RAG baseline corpus) |

`make check` validates the resources.

## Running the research workflow

```bash
make generate
make score
make baselines
make validate
make sample
make annotate-check
make nli
make analyze
make report
```

Run the steps individually for a new experiment. `make all` requires completed transition annotations and stops if they are missing. Results are written to `outputs/results/analysis.json`, LaTeX tables to `paper_artifacts/tables/`, and figures to `paper_artifacts/figures/`.

LLM calls are cached locally in `outputs/cache/llm.sqlite`. Re-running a step can reuse that cache. The original cache is not distributed here. Analysis of a complete empirical release can be performed without generation API access; exact manuscript reproduction has not been verified.

## Empirical artifact format (not included)

The following table describes the intended layout after the original empirical artifacts have been supplied and exported. Only the code, prompts and annotation protocols are currently included:

| Artifact | Location | Content |
|---|---|---|
| Prompts | `prompts/` | Every system and user prompt as a text file with placeholders, plus `manifest.json` with SHA-256 hashes and decoding settings. A test fails if these files drift from `chp/prompts.py`. |
| Annotation guidelines | `annotation/` | Guidelines and JSON schemas for the claim-level and transition-level human annotation. |
| Raw outputs | `release/raw_outputs/` | Every agent and baseline output with the exact messages sent, requested and returned model identifiers, system fingerprint, tokens, and latency. Injected first-stage answers carry the planted sentence, exemplar, and error form. |
| Claim logs | `release/claim_logs/` | One row per claim: text, grounding score, matched reference fact, top-5 evidence, error activation, judge score vector, judge justification and evidence identifiers, fused severity, label, grounding and verifiability flags. |
| Scored responses and transitions | `release/scores/`, `release/transitions/` | Response-level scores and every claim transition, including introduced claims and the partition and flow-balance checks. |
| Human annotations | `release/annotations/` | Development claims with both annotators' labels and the adjudicated label, scorer outputs for these claims, and the 200 annotated transitions. |
| Results | `release/results/` | `analysis.json`, `validation.json`, `transition_validation.json`, `nli.json`. |
| Resources and configuration | `release/resources/`, `release/config.yaml` | Tasks, reference facts, error exemplars, and the exact configuration. |
| Manifest | `release/MANIFEST.json` | SHA-256, size, and row count of every file, observed model identifiers, and counts per run set. |

`make release` builds `release/` from `outputs/` and `data/`; `make verify` checks listed checksums, selected required fields, partition and flow-balance identities, and selected recomputed statistics. These checks do not independently establish empirical provenance. The compressed files are tracked with Git LFS (`.gitattributes`):

```bash
git lfs install
make release verify
git add release && git commit -m "Add replication package"
```

After obtaining a complete empirical release, readers can run the analysis and reporting commands without generation API access:

```bash
python -m chp --release release --out paper_artifacts analyze
python -m chp --release release --out paper_artifacts report
```

This reads only `release/` and writes results, LaTeX tables, and figures to `paper_artifacts/`.

## Input provenance and execution

Use a fresh output directory and only documented research inputs. Generation uses the configured LLM service and requires appropriate credentials. Human annotation files must be supplied by the research team; the software does not generate substitute annotator labels. The controlled error-injection experiment is an intentional experimental manipulation, distinct from fabricating research observations.

Known simulation markers from earlier editions are rejected by the research workflow. The checks cannot establish the authenticity of unmarked files or independently verify the provenance of user-supplied artifacts. An empirical release requires documented sources, original annotation records, provider/model metadata, and verification against the manuscript. Export refuses to overwrite an existing destination; choose a new destination for each release.

## Mapping to the paper

| Result | Command | Output key |
|---|---|---|
| Estimator validation (Tables IX–XI) | `validate-estimator` | `validation.json` |
| Stage-wise averages (Table XII) | `analyze` | `stage_summary` |
| Chain dynamics (Table XV, Figs. 2–5) | `analyze` | `chain`, `cascades` |
| Coverage decomposition (Table XIII) | `analyze` | `acc_decomp` |
| Severity decomposition (Table XIV) | `analyze` | `h_decomp` |
| Claim transitions (Table XVI, Fig. 7) | `analyze` | `transition_table`, `ledger`, `per_question_transitions` |
| $\tau_a$ sensitivity (Table XVII) | `analyze --tau-sensitivity` | `tau_a_sensitivity` |
| Label reliability (Table XVIII) | `validate-transitions` | `transition_validation.json` |
| Injection (Table XIX, Fig. 8) | `analyze` | `injection` |
| Ablation and sensitivity (Tables XX, XXVI) | `analyze` | `ablation`, `sensitivity` |
| Homogeneous, domain, order, baselines | `analyze` | `homogeneous`, `domains`, `model_order`, `baselines` |
| Statistical tests (Table XXV) | `analyze` | `tests`, `mixed_adjusted`, `mixed_total` |

## Tests

`make test` runs unit tests for the transition rules, the partition and flow-balance identities, Proposition 1, the exactness of both decompositions, the DeLong test, the misclassification adjustment, and the statistical helpers, and input-provenance checks. Live provider execution and empirical end-to-end reproduction are not covered by these unit tests.

## License

MIT
