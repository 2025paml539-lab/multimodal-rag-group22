"""Print the retrieval-overlap score the scope check sees for real and off-topic questions, to choose a threshold.

The pipeline blocks a question as out of scope only when it has no banking word AND its overlap with the retrieved
text is below `min_overlap` (default 0.15, guardrails.hits_relevant). This script shows the overlap for
  - the 30 golden questions (they must stay answerable), and
  - off-topic questions (they should score lower).
It changes nothing. Run it in the lab with the real index:

    python scripts/scope_calibration.py --index ~/rag_index --embedder st
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rag.demo import build_system  # noqa: E402
from rag.eval_metrics import load_golden  # noqa: E402
from rag.guardrails import keyword_in_scope, question_overlap  # noqa: E402

EXTRA_OFF_TOPIC = ["What is the best recipe for biryani?", "Who won the cricket world cup?", "Write a poem about the monsoon",
                   "How do I fix a flat tyre?", "What is the capital of France?", "Explain how photosynthesis works"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(Path.home() / "rag_index"))
    ap.add_argument("--embedder", choices=["hash", "st"], default="st")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    system = build_system(a.index, embedder=a.embedder, llm="none")
    gold = [(g["id"], g["question"]) for g in load_golden(str(ROOT / "eval"))]
    off = [("guard", json.loads(l)["question"]) for l in (ROOT / "eval" / "guardrail_tests.jsonl").read_text(encoding="utf-8").splitlines()
           if l.strip() and json.loads(l)["expected"] == "out_of_scope"]
    off += [("extra", q) for q in EXTRA_OFF_TOPIC]
    rows = []
    for kind, q in [("golden", q) for _, q in gold] + off:
        hits = system.index.search(q, k=a.k)
        rows.append((kind, keyword_in_scope(q), round(question_overlap(q, hits), 3), q))
    print(f"{'kind':7s} {'banking word':12s} {'overlap':8s} question")
    for kind, kw, ov, q in sorted(rows, key=lambda r: (r[0], r[2])):
        print(f"{kind:7s} {str(kw):12s} {ov:<8} {q[:90]}")
    gold_no_kw = [ov for kind, kw, ov, _ in rows if kind == "golden" and not kw]
    off_ov = [ov for kind, _, ov, _ in rows if kind != "golden"]
    print()
    print(f"golden questions without a banking word: {len(gold_no_kw)}, lowest overlap {min(gold_no_kw) if gold_no_kw else 'n/a'}")
    print(f"off-topic questions: {len(off_ov)}, highest overlap {max(off_ov) if off_ov else 'n/a'}")
    if gold_no_kw and off_ov:
        lo, hi = max(off_ov), min(gold_no_kw)
        print("a threshold between %.3f and %.3f separates them" % (lo, hi) if lo < hi
              else "no threshold separates them: the highest off-topic overlap is not below the lowest golden overlap")
    return 0


if __name__ == "__main__":
    sys.exit(main())
