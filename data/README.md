# data/raw: the documents we used

147 public RBI PDFs, named by `doc_id` (`D001.pdf` to `D148.pdf`; `D130` is not in the lab copy). 106.6 MB in total, the largest file is 9.3 MB.
Every file's SHA-256 is in `corpus/manifest.csv`, which also gives the title and the source URL. Check them with:

```
python scripts/verify_raw.py
```

All of them are public documents from the RBI website, used for academic coursework (the `license_note` column of the manifest).

- 129 are Master Directions approved by the instructor on 21 Nov 2026. The other 18 were added by us later and were **not** approved by the instructor.
- `D147` is in the repository but fails to parse (a PyMuPDF error), so it is not in the index.
- The 20 synthetic slide decks are not here. They are in `corpus/sample_decks/` (decks `D149` onwards in the manifest) and are labelled synthetic.
- The index, the embeddings cache and model files are not committed (they are rebuilt by `scripts/ingest_corpus.py`).
