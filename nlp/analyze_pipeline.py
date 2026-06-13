"""Offline pipeline analysis against ground truth.

For each question reports: retrieval hit/miss, generation pass/fail, difficulty.
Helps identify where failures concentrate before changing code.
"""

import json
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
os.environ["HF_HOME"] = "/home/jupyter/TuringersTilAI/nlp/hf_cache"

from nlp_manager import NLPManager, _bm25_tokens

DATA_DIR = Path("/home/jupyter/advanced/nlp")
DOCS_DIR = DATA_DIR / "documents"
QUESTIONS_FILE = DATA_DIR / "nlp.jsonl"

AE_THRESHOLD = 0.9


def load_corpus_docs():
    docs = []
    for doc_file in sorted(DOCS_DIR.glob("*.txt")):
        doc_id = doc_file.stem
        text = doc_file.read_text()
        docs.append({"id": doc_id, "document": text})
    print(f"Loaded {len(docs)} documents")
    return docs


def simple_retrieval_hit(predicted_docs, source_docs):
    return any(d in predicted_docs for d in source_docs)


def simple_answer_match(predicted, reference, question):
    """Rough keyword match as proxy for AE model (avoid loading another model)."""
    if reference is None or reference == "":
        return predicted == ""
    if predicted == "":
        return False
    pred_tokens = set(_bm25_tokens(predicted))
    ref_tokens = set(_bm25_tokens(reference))
    if not ref_tokens:
        return False
    overlap = len(pred_tokens & ref_tokens) / len(ref_tokens)
    return overlap >= 0.5


def main():
    print("Loading questions...")
    with open(QUESTIONS_FILE) as f:
        instances = [json.loads(l) for l in f if l.strip()]
    print(f"Total questions: {len(instances)}")

    print("Loading NLP manager...")
    manager = NLPManager()

    print("Loading corpus...")
    docs = load_corpus_docs()
    manager.load_corpus(docs)
    print("Corpus loaded.\n")

    questions = [d["question"] for d in instances]

    print(f"Running qa_batch on {len(questions)} questions...")
    predictions = manager.qa_batch(questions)
    print("Done.\n")

    # Analyse results
    from collections import defaultdict
    stats = defaultdict(lambda: {"total": 0, "ret_hit": 0, "ret_miss": 0,
                                  "gen_pass": 0, "gen_fail": 0, "correct_abstain": 0})
    failures = []

    for inst, pred in zip(instances, predictions):
        diff = inst["difficulty"]
        src_docs = inst.get("source_docs", [])
        ref_answer = inst.get("answer") or ""
        answerable = inst.get("answerable", True)
        q = inst["question"]

        pred_docs = pred.get("documents", [])
        pred_ans = pred.get("answer", "")

        stats[diff]["total"] += 1
        stats["ALL"]["total"] += 1

        # L4: should return docs=[], answer=""
        if not answerable and not src_docs:
            correct = (pred_docs == [] and pred_ans == "")
            if correct:
                stats[diff]["correct_abstain"] += 1
                stats["ALL"]["correct_abstain"] += 1
            else:
                failures.append({"key": inst["key"], "diff": diff, "type": "L4_wrong",
                                  "q": q, "pred_docs": pred_docs, "pred_ans": pred_ans})
            continue

        # L5: should return docs=[source], answer=""
        if not answerable and src_docs:
            ret_ok = simple_retrieval_hit(pred_docs, src_docs)
            if ret_ok:
                stats[diff]["ret_hit"] += 1
                stats["ALL"]["ret_hit"] += 1
                if pred_ans == "":
                    stats[diff]["gen_pass"] += 1
                    stats["ALL"]["gen_pass"] += 1
                else:
                    stats[diff]["gen_fail"] += 1
                    stats["ALL"]["gen_fail"] += 1
                    failures.append({"key": inst["key"], "diff": diff, "type": "L5_hallucinated",
                                      "q": q, "pred_ans": pred_ans, "src_docs": src_docs})
            else:
                stats[diff]["ret_miss"] += 1
                stats["ALL"]["ret_miss"] += 1
                failures.append({"key": inst["key"], "diff": diff, "type": "ret_miss",
                                  "q": q, "src_docs": src_docs, "pred_docs": pred_docs})
            continue

        # L1/L2/L3: answerable
        ret_ok = simple_retrieval_hit(pred_docs, src_docs)
        if ret_ok:
            stats[diff]["ret_hit"] += 1
            stats["ALL"]["ret_hit"] += 1
            gen_ok = simple_answer_match(pred_ans, ref_answer, q)
            if gen_ok:
                stats[diff]["gen_pass"] += 1
                stats["ALL"]["gen_pass"] += 1
            else:
                stats[diff]["gen_fail"] += 1
                stats["ALL"]["gen_fail"] += 1
                failures.append({"key": inst["key"], "diff": diff, "type": "gen_fail",
                                  "q": q, "ref": ref_answer, "pred": pred_ans,
                                  "src_docs": src_docs, "pred_docs": pred_docs})
        else:
            stats[diff]["ret_miss"] += 1
            stats["ALL"]["ret_miss"] += 1
            failures.append({"key": inst["key"], "diff": diff, "type": "ret_miss",
                              "q": q, "src_docs": src_docs, "pred_docs": pred_docs})

    # Print summary
    print("=" * 60)
    print(f"{'Level':<6} {'Total':>6} {'RetHit':>8} {'RetMiss':>8} {'GenPass':>8} {'GenFail':>8}")
    print("-" * 60)
    for lvl in ["L1", "L2", "L3", "L4", "L5", "ALL"]:
        s = stats[lvl]
        if s["total"] == 0:
            continue
        ret_hit = s['ret_hit']
        ret_miss = s['ret_miss']
        abstain = s.get('correct_abstain', 0)
        gen_pass = s['gen_pass']
        gen_fail = s['gen_fail']
        print(f"{lvl:<6} {s['total']:>6} {ret_hit:>8} {ret_miss:>8} {gen_pass:>8} {gen_fail:>8}"
              + (f"  (abstain_correct={abstain})" if abstain else ""))

    print("\n--- Retrieval failures ---")
    ret_fails = [f for f in failures if f["type"] == "ret_miss"]
    print(f"Total: {len(ret_fails)}")
    for f in ret_fails[:10]:
        print(f"  [{f['diff']}] key={f['key']} src={f['src_docs']} pred={f['pred_docs']}")
        print(f"       Q: {f['q'][:100]}")

    print("\n--- Generation failures ---")
    gen_fails = [f for f in failures if f["type"] == "gen_fail"]
    print(f"Total: {len(gen_fails)}")
    for f in gen_fails[:10]:
        print(f"  [{f['diff']}] key={f['key']}")
        print(f"       Q: {f['q'][:100]}")
        print(f"       Ref: {f['ref'][:80]}")
        print(f"       Pred: {f['pred'][:80]}")

    print("\n--- L4/L5 failures ---")
    other_fails = [f for f in failures if f["type"] not in ("ret_miss", "gen_fail")]
    for f in other_fails[:10]:
        print(f"  [{f['diff']}] {f['type']} key={f['key']} pred_docs={f.get('pred_docs')} pred_ans={f.get('pred_ans','')[:60]}")

    # Save full results
    out_path = Path("/home/jupyter/nlp_analysis.json")
    with open(out_path, "w") as f:
        json.dump({"stats": {k: dict(v) for k, v in stats.items()}, "failures": failures}, f, indent=2)
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    main()
