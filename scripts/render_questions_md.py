"""Render nlp/questions/all.jsonl into nlp/QUESTIONS_BY_DIFFICULTY.md"""
import json
from pathlib import Path
from collections import defaultdict

src = Path(__file__).parent.parent / "nlp" / "questions" / "all.jsonl"
out = Path(__file__).parent.parent / "nlp" / "QUESTIONS_BY_DIFFICULTY.md"

rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
groups = defaultdict(list)
for r in rows:
    groups[r.get("difficulty","?")].append(r)

DESCRIPTIONS = {
    "L1": "Direct extraction — answer found verbatim in one document",
    "L2": "Combination — answer requires merging info within one document",
    "L3": "Cross-doc — answer requires info from multiple documents",
    "L4": "Unanswerable — question references real-world entities not in corpus → return docs=[], answer=\"\"",
    "L5": "False premise — question has wrong assumption but corpus ref exists → return docs=[X], answer=\"\"",
}

lines = ["# NLP Training Questions by Difficulty\n",
         f"Total: {len(rows)} questions across 5 difficulty levels.\n",
         "Each entry: `QUESTION  ||  ANSWER: <expected>  ||  DOCS: [source_doc_ids]`\n",
         "L4 and L5 entries have empty ANSWER — returning non-empty for these scores 0.\n"]

for lvl in ("L1","L2","L3","L4","L5"):
    qs = groups[lvl]
    lines.append(f"\n---\n\n## {lvl} — {DESCRIPTIONS[lvl]}  ({len(qs)} questions)\n")
    for r in qs:
        src_docs = r.get("source_docs", [])
        ids = ", ".join(str(d) for d in src_docs)
        ans = (r.get("answer") or "").replace("\n", " ").strip()
        ans_display = ans[:150] + ("…" if len(ans) > 150 else "")
        lines.append(f"- **Q:** {r['question']}\n")
        if ans_display:
            lines.append(f"  **A:** {ans_display}\n")
        else:
            lines.append(f"  **A:** *(empty)*\n")
        lines.append(f"  **Docs:** `[{ids}]`\n")

out.write_text("".join(lines))
print(f"Written {len(rows)} questions to {out}")
