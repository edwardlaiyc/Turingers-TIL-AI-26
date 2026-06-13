"""NLP retrieval-only pipeline: BM25Plus (stopwords + Snowball stemming) -> top-6 chunks, max 2 per doc. No dense embedding, no reranker."""

import re

import numpy as np
from rank_bm25 import BM25Plus
from nltk.stem.snowball import SnowballStemmer
from transformers import AutoTokenizer

# Hyphenated/numeric compound tokens (e.g. 77-031, WH-3, 2118-09-02, NDL-TEC-001)
# emitted verbatim alongside the split \w+ forms for better ID matching
_HYPHEN_TOKEN_RE = re.compile(r'[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+')

# Body-section header: ## or ### followed by content
_BODY_SECTION_RE = re.compile(r'^#{2,3}\s+\S', re.MULTILINE)
# Line-start key-value pattern: **KEY:** value  or  ALL_CAPS_KEY: value
_KV_LINE_RE = re.compile(r'^(\*\*[^*]+:?\*\*:?|[A-Z][A-Z0-9 _/\-]*:)\s*')
# Any # header line, capturing the text after the hashes
_HASH_HDR_RE = re.compile(r'^#{1,3}\s+(.+)', re.MULTILINE)
# A line that is purely **bold** with nothing else
_BOLD_ONLY_LINE_RE = re.compile(r'^\*\*([^*]+)\*\*\s*$', re.MULTILINE)
# SUBJECT field (case-insensitive, markdown bold or plain)
_SUBJECT_RE = re.compile(r'(?i)(?:\*\*subject[^*]*\*\*:?|subject:)\s*(.+)')

BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"

CHUNK_TOKENS = 384
CHUNK_STRIDE = 288
TOP_CHUNKS   = 6

# L4 abstention: low BM25 score + (low vocab coverage OR real-year marker).
# Corpus uses PCE dates; years 2018-2026 are absent → strong real-world signal.
# Calibrated on 993 train + 116 synthetic L4s: 16/16 L4 caught, 0 false positives.
L4_SCORE_THRESHOLD    = 50.0
L4_COVERAGE_THRESHOLD = 0.89
# Gregorian years 2018-2026 and "Q[1-4] 202x" — never appear in the PCE corpus
_L4_YEAR_RE = re.compile(r'\b(201[89]|202[0-6])\b|Q[1-4]\s+202\d')

# Standard English stopwords (Lucene/Snowball set, inlined to avoid nltk data download)
STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "get", "got", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
    "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't",
    "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what",
    "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's",
    "whom", "why", "why's", "will", "with", "won't", "would", "wouldn't", "you",
    "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves",
})

_STEMMER = SnowballStemmer("english")


def _bm25_tokens(text: str) -> list[str]:
    # Raw hyphenated forms first so compound IDs (77-031, WH-3, NDL-TEC-001) match exactly
    raw = [m.group(0).lower() for m in _HYPHEN_TOKEN_RE.finditer(text)]
    stemmed = [_STEMMER.stem(t) for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]
    return raw + stemmed


class NLPManager:

    loaded = False

    def __init__(self):
        self.bge_tok = AutoTokenizer.from_pretrained(BGE_MODEL_ID)

        self.bm25 = None
        self.chunks: list[str] = []
        self.chunk_doc_ids: list[str] = []
        self.loaded = False

    def _sliding_chunks(self, text: str) -> list[str]:
        ids = self.bge_tok.encode(text, add_special_tokens=False)
        chunks = []
        for start in range(0, max(len(ids), 1), CHUNK_STRIDE):
            window = ids[start: start + CHUNK_TOKENS]
            if not window:
                break
            chunks.append(self.bge_tok.decode(window, skip_special_tokens=True))
            if start + CHUNK_TOKENS >= len(ids):
                break
        return chunks

    def _split_on_separator(self, text: str) -> list[str]:
        return [b.strip() for b in re.split(r"\n-{3,}\n", text) if b.strip()]

    def _is_body_block(self, block: str) -> bool:
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if not lines:
            return False
        has_sec_hdr = bool(_BODY_SECTION_RE.search(block))
        has_hash = bool(re.search(r"^#{1,3}\s+\S", block, re.MULTILINE))
        all_italic = all(ln.strip().startswith("*") and not ln.strip().startswith("**") for ln in lines)
        prose = [
            ln for ln in lines
            if len(ln) > 80
            and not re.match(r"^#{1,3}\s", ln)
            and not _KV_LINE_RE.match(ln.strip())
        ]
        if has_sec_hdr and len(lines) > 3:
            return True
        if len(prose) >= 2:
            return True
        if prose and not all_italic and not has_hash and len(block) > 400:
            return True
        return False

    def _extract_title(self, header_text: str) -> str:
        hdrs = _HASH_HDR_RE.findall(header_text)
        if hdrs:
            return max(hdrs, key=len).strip()
        m = _SUBJECT_RE.search(header_text)
        if m:
            return m.group(1).strip()
        bold_lines = _BOLD_ONLY_LINE_RE.findall(header_text)
        non_kv = [b for b in bold_lines if not b.rstrip().endswith(":")]
        if non_kv:
            return max(non_kv, key=len).strip()
        for ln in header_text.split("\n"):
            if ln.strip():
                return ln.strip()
        return ""

    def _chunk_document(self, text: str) -> list[str]:
        blocks = self._split_on_separator(text)
        if not blocks:
            return self._sliding_chunks(text)
        if len(blocks) == 1:
            return self._sliding_chunks(blocks[0])

        n_meta = len(blocks)
        for i, block in enumerate(blocks):
            if self._is_body_block(block):
                n_meta = i
                break

        if n_meta == 0:
            return self._sliding_chunks(text)

        header_text = "\n\n---\n\n".join(blocks[:n_meta])
        header_ids = self.bge_tok.encode(header_text, add_special_tokens=False)
        if len(header_ids) > CHUNK_TOKENS:
            header_text = self.bge_tok.decode(header_ids[:CHUNK_TOKENS], skip_special_tokens=True)

        body_blocks = blocks[n_meta:]
        if not body_blocks:
            return [header_text]

        title = self._extract_title(header_text)
        title_ids = self.bge_tok.encode(title, add_special_tokens=False) if title else []
        body_budget = max(CHUNK_TOKENS - len(title_ids), 64)

        chunks = [header_text]
        for block in body_blocks:
            body_ids = self.bge_tok.encode(block, add_special_tokens=False)
            if len(body_ids) <= body_budget:
                body_text = self.bge_tok.decode(body_ids, skip_special_tokens=True)
                chunks.append(f"{title}\n\n{body_text}" if title else body_text)
            else:
                for start in range(0, len(body_ids), CHUNK_STRIDE):
                    window = body_ids[start: start + body_budget]
                    if not window:
                        break
                    body_text = self.bge_tok.decode(window, skip_special_tokens=True)
                    chunks.append(f"{title}\n\n{body_text}" if title else body_text)
                    if start + body_budget >= len(body_ids):
                        break
        return chunks

    def load_corpus(self, documents: list) -> None:
        self.chunks = []
        self.chunk_doc_ids = []

        for doc in documents:
            if isinstance(doc, dict):
                doc_id = doc.get("id", "")
                text = doc.get("document", "") or doc.get("text", "")
            else:
                doc_id = ""
                text = doc

            for chunk in self._chunk_document(text):
                self.chunks.append(chunk)
                self.chunk_doc_ids.append(doc_id)

        tokenized = [_bm25_tokens(c) for c in self.chunks]
        self.bm25 = BM25Plus(tokenized, k1=1.2, b=0.5)
        self.corpus_vocab: frozenset[str] = frozenset(tok for toks in tokenized for tok in toks)
        self.loaded = True

    def qa(self, question: str) -> dict:
        return self.qa_batch([question])[0]

    def qa_batch(self, questions: list[str]) -> list[dict]:
        if not self.loaded or self.bm25 is None:
            return [{"documents": [], "answer": ""} for _ in questions]

        results = []
        for q in questions:
            q_tokens = _bm25_tokens(q)
            scores = self.bm25.get_scores(q_tokens)
            top1 = float(scores.max()) if scores.size else 0.0

            # L4 abstention: low score + (low coverage OR real Gregorian year in question)
            if q_tokens and top1 < L4_SCORE_THRESHOLD:
                coverage = sum(1 for t in q_tokens if t in self.corpus_vocab) / len(q_tokens)
                if coverage < L4_COVERAGE_THRESHOLD or _L4_YEAR_RE.search(q):
                    results.append({"documents": [], "answer": ""})
                    continue

            # Walk ranked list accepting at most 2 chunks per doc so that
            # cross-doc questions (L3) can include chunks from 2 distinct docs.
            ranked = np.argsort(scores)[::-1]
            doc_chunk_counts: dict[str, int] = {}
            top_ids: list[int] = []
            for idx in ranked.tolist():
                if len(top_ids) >= TOP_CHUNKS:
                    break
                did = self.chunk_doc_ids[idx]
                if doc_chunk_counts.get(did, 0) < 2:
                    top_ids.append(idx)
                    doc_chunk_counts[did] = doc_chunk_counts.get(did, 0) + 1

            seen: set[str] = set()
            doc_ids: list[str] = []
            for idx in top_ids:
                did = self.chunk_doc_ids[idx]
                if did and did not in seen:
                    seen.add(did)
                    doc_ids.append(did)
            answer = "\n\n---\n\n".join(self.chunks[idx] for idx in top_ids)
            results.append({"documents": doc_ids, "answer": answer})

        return results
