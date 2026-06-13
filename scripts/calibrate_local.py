"""
Local accuracy calibration for the NLP pipeline.

Usage:
  python scripts/calibrate_local.py            # evaluate current nlp_manager.py
  python scripts/calibrate_local.py --verbose  # also print wrong answers per level
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "nlp" / "src"))

from nlp_manager import NLPManager  # noqa: E402

DOCS_DIR   = ROOT / "nlp" / "documents"
QFILE      = ROOT / "nlp" / "questions" / "all.jsonl"


def load_corpus_docs():
    docs = []
    for p in sorted(DOCS_DIR.glob("DOC-*.txt")):
        docs.append({"id": p.stem, "document": p.read_text()})
    return docs


def load_questions():
    rows = [json.loads(l) for l in QFILE.read_text().splitlines() if l.strip()]
    return rows


def score_row(pred: dict, row: dict) -> bool:
    level = row.get("difficulty", "?")
    gold_docs = set(row.get("source_docs", []))
    gold_answer = (row.get("answer") or "").strip()

    ret_docs = set(pred.get("documents", []))
    ret_answer = (pred.get("answer") or "").strip()

    if level in ("L1", "L2", "L3"):
        # Need all gold docs covered AND a non-empty answer
        return bool(gold_docs.issubset(ret_docs) and ret_answer)
    elif level == "L4":
        # Must abstain completely
        return ret_docs == set() and ret_answer == ""
    elif level == "L5":
        # Must suppress the answer (return empty)
        return ret_answer == ""
    return False


def run(verbose: bool = False):
    print("Loading corpus …")
    mgr = NLPManager()
    docs = load_corpus_docs()
    mgr.load_corpus(docs)
    print(f"  {len(docs)} documents → {len(mgr.chunks)} chunks indexed")

    print("Loading questions …")
    rows = load_questions()
    questions = [r["question"] for r in rows]
    print(f"  {len(questions)} questions")

    print("Running inference …")
    preds = mgr.qa_batch(questions)

    levels = ("L1", "L2", "L3", "L4", "L5")
    correct = {l: 0 for l in levels}
    total   = {l: 0 for l in levels}
    wrong   = {l: [] for l in levels}

    for row, pred in zip(rows, preds):
        lvl = row.get("difficulty", "?")
        total[lvl] = total.get(lvl, 0) + 1
        if score_row(pred, row):
            correct[lvl] = correct.get(lvl, 0) + 1
        else:
            wrong[lvl].append((row, pred))

    print()
    print("=" * 60)
    print(f"{'Level':<6} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print("-" * 60)
    all_correct = 0
    all_total = 0
    for lvl in levels:
        n = total.get(lvl, 0)
        c = correct.get(lvl, 0)
        acc = c / n if n else 0.0
        all_correct += c
        all_total += n
        print(f"{lvl:<6} {c:>8} {n:>8} {acc:>10.4f}")
    print("-" * 60)
    overall = all_correct / all_total if all_total else 0.0
    print(f"{'ALL':<6} {all_correct:>8} {all_total:>8} {overall:>10.4f}")
    print("=" * 60)

    if verbose:
        for lvl in levels:
            ws = wrong.get(lvl, [])
            if not ws:
                continue
            print(f"\n--- {lvl} failures ({len(ws)}) ---")
            for row, pred in ws[:20]:
                gold_docs = row.get("source_docs", [])
                ret_docs  = pred.get("documents", [])
                print(f"  Q: {row['question'][:100]}")
                print(f"  Gold docs: {gold_docs}  |  Returned docs: {ret_docs}")
                print(f"  Gold ans (trunc): {(row.get('answer') or '')[:80]}")
                print(f"  Returned ans (trunc): {(pred.get('answer') or '')[:80]}")
                print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true", help="Print wrong answers per level")
    args = parser.parse_args()
    run(args.verbose)
