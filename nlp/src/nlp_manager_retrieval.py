"""NLP retrieval-only pipeline: hybrid retrieval (FAISS + BM25 + RRF) -> cross-encoder rerank -> top-3 chunks above threshold. No LLM generation."""

import re

import numpy as np
import torch
import faiss
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

BGE_MODEL_ID      = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL_ID = "BAAI/bge-reranker-v2-m3"

CHUNK_TOKENS   = 384
CHUNK_STRIDE   = 288
DENSE_TOP_K    = 15
SPARSE_TOP_K   = 15
RERANK_TOP_K   = 12
RERANK_BATCH   = 128
RRF_K          = 60
BM25_WEIGHT    = 1.5
TOP_CHUNKS     = 3
REL_THRESHOLD  = 0.0
BGE_PREFIX     = "Represent this sentence for searching relevant passages: "


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vecs / norms).astype(np.float32)


def _bm25_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class NLPManager:

    loaded = False

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        self.bge_tok = AutoTokenizer.from_pretrained(BGE_MODEL_ID)
        self.bge = AutoModel.from_pretrained(
            BGE_MODEL_ID, torch_dtype=dtype
        ).to(self.device).eval()

        self.reranker_tok = AutoTokenizer.from_pretrained(RERANKER_MODEL_ID)
        self.reranker = AutoModelForSequenceClassification.from_pretrained(
            RERANKER_MODEL_ID, torch_dtype=dtype
        ).to(self.device).eval()

        self.index = None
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

    def _is_pure_metadata_block(self, block: str) -> bool:
        if len(block) > 400 or block.count("\n") > 8:
            return False
        if re.search(r"^#{1,3}\s+\S", block, re.MULTILINE):
            return False
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if not lines:
            return False
        kv_pattern = re.compile(r"^(\*\*[^*]+:\*\*|\*\*[^*]+\*\*\s*:|[A-Z][A-Z0-9 _/\-]+:)")
        kv_lines = sum(1 for ln in lines if kv_pattern.match(ln.strip()))
        return kv_lines >= max(2, len(lines) // 2)

    def _chunk_document(self, text: str) -> list[str]:
        blocks = self._split_on_separator(text)
        if not blocks:
            return self._sliding_chunks(text)
        if len(blocks) == 1:
            return self._sliding_chunks(blocks[0])

        block1_is_title = len(blocks) >= 2 and bool(re.search(r"^#{1,3}\s+\S", blocks[1], re.MULTILINE))
        n_meta = 2 if (self._is_pure_metadata_block(blocks[0]) and len(blocks) >= 3 and block1_is_title) else 1
        metadata = "\n\n---\n\n".join(blocks[:n_meta])
        body_blocks = blocks[n_meta:]

        meta_ids = self.bge_tok.encode(metadata, add_special_tokens=False)
        body_budget = max(CHUNK_TOKENS - len(meta_ids), 64)

        chunks = []
        for block in body_blocks:
            body_ids = self.bge_tok.encode(block, add_special_tokens=False)
            if len(body_ids) <= body_budget:
                body_text = self.bge_tok.decode(body_ids, skip_special_tokens=True)
                chunks.append(f"{metadata}\n\n{body_text}")
            else:
                for start in range(0, len(body_ids), CHUNK_STRIDE):
                    window = body_ids[start: start + body_budget]
                    if not window:
                        break
                    body_text = self.bge_tok.decode(window, skip_special_tokens=True)
                    chunks.append(f"{metadata}\n\n{body_text}")
                    if start + body_budget >= len(body_ids):
                        break
        return chunks

    def _embed(self, texts: list[str], batch: int = 64) -> np.ndarray:
        all_vecs = []
        for i in range(0, len(texts), batch):
            enc = self.bge_tok(
                texts[i: i + batch], padding=True, truncation=True,
                max_length=512, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                cls = self.bge(**enc).last_hidden_state[:, 0, :]
            all_vecs.append(cls.float().cpu().numpy())
        return _normalize(np.concatenate(all_vecs))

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

        embeddings = self._embed(self.chunks)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

        self.bm25 = BM25Okapi([_bm25_tokens(c) for c in self.chunks])
        self.loaded = True

    def _retrieve_candidates(self, question: str, q_vec: np.ndarray) -> list[int]:
        _, dense_ids = self.index.search(q_vec.reshape(1, -1), DENSE_TOP_K)
        dense_ranked = [int(i) for i in dense_ids[0] if i >= 0]
        bm25_scores = self.bm25.get_scores(_bm25_tokens(question))
        sparse_ranked = np.argsort(bm25_scores)[::-1][:SPARSE_TOP_K].tolist()
        fused: dict[int, float] = {}
        for rank, idx in enumerate(dense_ranked):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank)
        for rank, idx in enumerate(sparse_ranked):
            fused[idx] = fused.get(idx, 0.0) + BM25_WEIGHT / (RRF_K + rank)
        return sorted(fused, key=fused.__getitem__, reverse=True)[:RERANK_TOP_K]

    def _batch_rerank(
        self, questions: list[str], candidate_id_lists: list[list[int]]
    ) -> list[list[tuple[int, float]]]:
        all_pairs: list[tuple[str, str]] = []
        offsets = [0]
        for q, cids in zip(questions, candidate_id_lists):
            for idx in cids:
                all_pairs.append((q, self.chunks[idx]))
            offsets.append(len(all_pairs))

        scores: list[float] = []
        for i in range(0, len(all_pairs), RERANK_BATCH):
            batch = all_pairs[i: i + RERANK_BATCH]
            enc = self.reranker_tok(
                [p[0] for p in batch], [p[1] for p in batch],
                padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                logits = self.reranker(**enc).logits.squeeze(-1).float().cpu()
            vals = logits.tolist() if logits.dim() > 0 else [logits.item()]
            scores.extend(vals)

        result = []
        for i, cids in enumerate(candidate_id_lists):
            s, e = offsets[i], offsets[i + 1]
            ranked = sorted(zip(cids, scores[s:e]), key=lambda x: x[1], reverse=True)
            result.append(ranked)
        return result

    def qa(self, question: str) -> dict:
        return self.qa_batch([question])[0]

    def qa_batch(self, questions: list[str]) -> list[dict]:
        if not self.loaded or self.index is None or self.bm25 is None:
            return [{"documents": [], "answer": ""} for _ in questions]

        q_vecs = self._embed([BGE_PREFIX + q for q in questions])
        candidate_lists = [
            self._retrieve_candidates(q, q_vecs[i]) for i, q in enumerate(questions)
        ]
        reranked_lists = self._batch_rerank(questions, candidate_lists)

        results = []
        for ranked in reranked_lists:
            top = ranked[:TOP_CHUNKS]
            if not top or top[0][1] < REL_THRESHOLD:
                results.append({"documents": [], "answer": ""})
                continue
            kept = [(idx, score) for idx, score in top if score >= REL_THRESHOLD]
            seen: set[str] = set()
            doc_ids: list[str] = []
            for idx, _ in kept:
                did = self.chunk_doc_ids[idx]
                if did and did not in seen:
                    seen.add(did)
                    doc_ids.append(did)
            answer = "\n\n---\n\n".join(self.chunks[idx] for idx, _ in kept)
            results.append({"documents": doc_ids, "answer": answer})

        return results
