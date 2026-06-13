"""Build a small diversified ASR subset for fast iteration."""

from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path


DATA_DIR = Path("/home/jupyter/advanced/asr")
JSONL_PATH = DATA_DIR / "asr.jsonl"
OUTPUT_PATH = Path("/home/jupyter/asr_diverse_subset.json")

PER_LANG = 12


def is_mixed_tamil(text: str) -> bool:
    for ch in text:
        if ord(ch) <= 127:
            continue
        name = unicodedata.name(ch, "")
        if "TAMIL" not in name and "LATIN" not in name:
            return True
    return False


def transcript_len(item: dict) -> int:
    text = (item.get("transcript") or "").strip()
    if item["language"] == "chinese":
        return len(text.replace(" ", ""))
    return len(text.split())


def pick_quantiles(items: list[dict], k: int) -> list[dict]:
    items = [item for item in items if transcript_len(item) > 0]
    if not items:
        return []
    ordered = sorted(items, key=lambda x: (transcript_len(x), x["audio"]))
    if len(ordered) <= k:
        return ordered
    picks = []
    used = set()
    for i in range(k):
        idx = round(i * (len(ordered) - 1) / max(1, k - 1))
        while idx in used and idx + 1 < len(ordered):
            idx += 1
        while idx in used and idx - 1 >= 0:
            idx -= 1
        used.add(idx)
        picks.append(ordered[idx])
    return picks


def main() -> None:
    rows = []
    with JSONL_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if not (row.get("transcript") or "").strip():
                    continue
                rows.append(row)

    by_lang: dict[str, list[dict]] = {}
    for row in rows:
        by_lang.setdefault(row["language"], []).append(row)

    subset = []
    summary = {}
    for lang, items in sorted(by_lang.items()):
        if lang != "tamil":
            chosen = pick_quantiles(items, PER_LANG)
        else:
            mixed = [x for x in items if is_mixed_tamil((x.get("transcript") or "").strip())]
            clean = [x for x in items if not is_mixed_tamil((x.get("transcript") or "").strip())]
            chosen = pick_quantiles(clean, PER_LANG // 3) + pick_quantiles(mixed, PER_LANG - (PER_LANG // 3))
            chosen = sorted(chosen, key=lambda x: (transcript_len(x), x["audio"]))
        subset.extend(chosen)
        summary[lang] = {
            "count": len(chosen),
            "min_len": min(transcript_len(x) for x in chosen),
            "max_len": max(transcript_len(x) for x in chosen),
            "mean_len": round(sum(transcript_len(x) for x in chosen) / len(chosen), 2),
        }
        if lang == "tamil":
            summary[lang]["mixed_count"] = sum(is_mixed_tamil((x.get("transcript") or "").strip()) for x in chosen)

    payload = {
        "data_dir": str(DATA_DIR),
        "items": subset,
        "summary": summary,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
