# Multimodal Document Retrieval System — Group 22

**PCAM\* ZG516 Applied Generative AI · Group Major Project / Assignment 2 · Part A (12 marks)**
Deadline: Sunday 6 December 2026, 11:59 PM (extended; the Taxila reminder shows this date, the original date in the brief was 30 November 2026)

| Member | BITS ID | Main area |
|---|---|---|
| Nandhaluru Kishore | 2025paml539 | Core pipeline: parsing, embeddings, vector index, retrieval, memory, lab lead |
| Vishruth M | 2025paml536 | Corpus, inventory, metadata ontology, model serving |
| Satya Prakash | 2025paml561 | Golden set, evaluation, prompt variants, self-improving loop |
| Takkars Bhavani | 2025paml562 | Guardrails, tests, non-functional benchmark, demo app, report |

These are the roles in the project plan. Each member's own contribution statement says what they did. The repository history records the code under Kishore's account, except 8 commits by Vishruth (see report section 13.3).

> **Important: this project runs in the BITS lab, not on a laptop.**
> The real runs need the lab's NVIDIA A100 80 GB (OCR, embeddings and hundreds of LLM calls). A laptop is only for
> editing code and running the offline tests. Setup is in [`docs/LAB_SETUP.md`](docs/LAB_SETUP.md).

## What we are building

A system that answers questions from at least 100 public banking PDFs and presentations, using their **text, tables and
images**, and cites the document and page for every answer. It refuses when there is no evidence.

- **Domain:** Indian banking and financial regulation (RBI circulars and master directions, public bank presentations,
  financial-literacy decks).
- **User:** a bank compliance or customer-support analyst who needs a sourced answer from long documents.
- **Why retrieval and not fine-tuning:** the sources are long and change over time, and every answer must be traceable
  to a page. Retrieval gives that without training a model.
- **Approval:** the instructor approved the corpus and scenario by email on 21 Nov 2026.

Targets from the brief: 100+ documents; 30+ golden questions; P95 query latency under 90 s; guardrails and DoS checks
under 6 s; the same answer on 5+ repeated runs; fewer tokens than a naive "send whole pages" baseline.

## Documents
| File | What it is |
|---|---|
| [`submission/Group22_Assignment2_PartA_Submission_Summary.pdf`](submission/Group22_Assignment2_PartA_Submission_Summary.pdf) | Index of every Part A deliverable with full links |
| [`report/REPORT_DRAFT.md`](report/REPORT_DRAFT.md) | The Part A report source (`report/build_pdf.py` builds the PDF) |
| [`results/README.md`](results/README.md) | Which result folder is which. **Report numbers come from `results/final_30/` and `results/e10/`** |
| [`PROJECT_PLAN.md`](PROJECT_PLAN.md) | Roles, rubric mapping, plan, status |
| [`docs/HLD.md`](docs/HLD.md), [`docs/LLD.md`](docs/LLD.md), [`docs/constraint_map.md`](docs/constraint_map.md) | Design diagrams and the map from each brief constraint to a design decision |
| [`docs/guardrails.md`](docs/guardrails.md) | Guardrail specification (input, output, rate limiter) and its limits |
| [`docs/LAB_SETUP.md`](docs/LAB_SETUP.md), [`docs/LAB_RUNBOOK.md`](docs/LAB_RUNBOOK.md) | Lab setup, and the run order for ingest and experiments |
| [`docs/DEMO.md`](docs/DEMO.md) | The demo front ends: lab notebook and Streamlit app |
| [`docs/WORK_LOG.md`](docs/WORK_LOG.md) | Dated history by branch |
| [`docs/PART_B_LINKS.md`](docs/PART_B_LINKS.md) | Where each member's individual Part B work is |
| `scripts/lab_start.sh` | Start-of-session script (starts Ollama on the GPU, pulls the model) |

## Online app
https://banking-rag-group22.streamlit.app/ shows the results, the corpus and questions, how we built it, and an Ask page that **replays answers recorded in the lab** (nothing is generated online). Live answers need the lab or a local Ollama: use `notebooks/live_demo.ipynb` in the lab, or `streamlit run app/streamlit_app.py`.

## Main results (30 hand-checked golden questions, lab A100, qwen3:8b through Ollama, MiniLM)
Recall@5 0.867, MRR 0.666. Correct 0.833 by the automatic check and 28 of 30 by hand review. P95 latency 1.04 s, guardrails P95 4.9 ms, 39.9 percent fewer prompt words than whole pages. Plain BM25 scored higher than the hybrid (0.933 / 0.706). The self-improving loop gave no gain. Answers repeat identically 90 percent of the time. Limits: 2 image questions (both synthetic), one model, OCR on the decks and first documents only, D147 failed to parse. Details and sources: `report/REPORT_DRAFT.md` and `results/README.md`.

## Run the offline tests (any laptop, no GPU)

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .
```
The tests use a fake model and a hash embedder. They check the code and are **not results**.

## Repository layout
```
data/raw/      the 147 public RBI PDFs used (D001 to D148, D130 is not in the lab copy); hashes in corpus/manifest.csv, details in data/README.md
corpus/        manifest.csv and doc_metadata.csv: one row per document. sample_decks/ holds the 20 synthetic decks
src/rag/       elements, chunking, parsers, ocr, embedding, index, memory, llm, prompts, guardrails, pipeline, eval_metrics, auto_eval, demo
prompts/       Jinja2 prompt templates
eval/          golden_*.jsonl (30 questions), guardrail_tests.jsonl, synthetic/ (60 synthetic-deck questions)
results/       experiment outputs; every reported number comes from a file here (see results/README.md)
docs/          design, guardrail spec, lab guides, demo, work log
app/           Streamlit app
notebooks/     part_a_demo.ipynb (executed in the lab, outputs stored), live_demo.ipynb (lab demo)
report/        report source and PDF builder
scripts/       ingest_corpus.py, run_experiments.py, e10_demo.py, bench_speed.py, lab_start.sh and helpers
tests/         offline tests (fake model, no GPU)
evidence/      lab session evidence
contributions/ the signed individual contribution statements
ontology.yaml  metadata ontology
```

## Compute

| Task | Where |
|---|---|
| Write code, edit documents, offline tests | personal laptop |
| Ingestion, embeddings, retrieval metrics, LLM runs, benchmarks, demo | BITS lab: Kubeflow notebook, NVIDIA A100 80 GB |

Lab software that works with the lab's driver 535: PyTorch 2.8.0+cu128, Ollama 0.12.6. Do not upgrade either.

## Status (28 Nov 2026, night)
Dated history by branch: [`docs/WORK_LOG.md`](docs/WORK_LOG.md). Real lab results: [`results/README.md`](results/README.md).
- [x] Instructor approval of corpus and scenario (21 Nov)
- [x] Lab environment (A100, PyTorch 2.8.0+cu128, Ollama 0.12.6) and the lab runbook
- [x] Core code `src/rag/` and 100 offline tests
- [x] Parsers on real documents, OCR, embeddings, saved index: 166 of 167 files, 20,339 chunks
- [x] Corpus manifest, ontology, metadata, inventory, 20 synthetic decks
- [x] 30 golden questions with a dev and test split (each checked against its PDF page; each member confirmed their rows)
- [x] Metrics, 5-style prompt ablation, automatic evaluation, self-improving loop (E5, E5B, E7, E8)
- [x] Guardrails, rate limiter, E9; HLD, LLD, constraint map
- [x] Retrieval E3, chunking E2, memory E4, non-functional benchmark E6: real lab runs in `results/final_30/`
- [x] E10 integrated demonstration (`results/e10/`) and executed notebook `notebooks/part_a_demo.ipynb`
- [x] Demo front ends: lab notebook `notebooks/live_demo.ipynb` and the online Streamlit app
- [x] Report draft with title page, abstract, tables, lessons, conclusion and AI declaration (`report/REPORT_DRAFT.md`)
- [ ] Demo video (8 to 10 minutes), to be recorded
- [ ] Signed contribution statements from all four members
- [ ] Final report PDF
- [ ] Part B (each member, own repository)

## Rules we follow

- No confidential, proprietary or personal data. Public documents only.
- Branch per person, pull request into `main`, offline tests pass before every push.
- No secrets in the repository. The raw documents are public RBI PDFs and are committed in `data/raw/`; model files and the built index are not.
- Every number in the report comes from a result file in this repository.
