# Optional lab rerun (after the final results; the reported run is not touched)

The reported numbers come from `results/final_30/` and an index built **before** these fixes. Everything below writes to **new** folders, so `results/final_30/` and `~/rag_index` stay as they are. Nothing here has been run yet, so there are no results to report from it. Adopt a result in the report only after it has been run in the lab and read from its file.

Start a lab session as usual (`docs/LAB_RUNBOOK.md`), then `git pull`.

## 1. D147 and OCR for D145 and D146
D147 failed in the final run (a one-component DeviceN image, now handled in `src/rag/parsers.py`; it parses locally). D145 and D146 hold chart images whose words were not read because OCR was skipped for most PDFs.

```bash
cp -r ~/rag_index ~/rag_index_final30                                   # keep the reported index
python scripts/ingest_corpus.py --embedder st --workers 5 --out ~/rag_index_v2     # D147 is parsed now (no OCR)
rm ~/rag_cache/parsed/D145.json ~/rag_cache/parsed/D146.json            # force these two to be parsed again
python scripts/ingest_corpus.py --embedder st --ocr --workers 5 --out ~/rag_index_v2   # only the uncached documents (D145, D146) run OCR
```
OCR was 9 to 15 s per image in the lab, so this can take a long time; watch `~/rag_cache` and stop it if it is too slow.

## 2. Stricter off-topic threshold
```bash
python scripts/scope_calibration.py --index ~/rag_index_v2 --embedder st
```
The table shows, for every golden question and several off-topic questions, whether it has a banking word and its overlap with the retrieved text. The script says whether a threshold separates them. If one does, change `min_overlap` in `hits_relevant` (`src/rag/guardrails.py`, now 0.15) and rerun E9. If none does, keep 0.15 and say so.

## 3. The 30 questions with the CREATE prompt on the new index
```bash
bash scripts/lab_start.sh qwen3:8b
python scripts/run_experiments.py --embedder st --llm ollama --model qwen3:8b \
  --index-path ~/rag_index_v2 --variant create --results results/final_30_create_v2 --experiments E3,E5,E5B,E6
```
Compare `results/final_30_create_v2/e5_summary.json` with `results/final_30/e5_summary.json`, then add a line to `results/README.md` saying what the new folder is.

## 4. More image-based golden questions
This needs a person: find real pages with a chart or an image whose value can be asked, write the question and the answer from the page, add the row to a `eval/golden_<name>.jsonl` file with the page checked against the PDF, and mark it `modality: image`.
