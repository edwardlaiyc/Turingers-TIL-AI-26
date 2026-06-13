"""Fast GPU evaluation harness for ASR inference variants on a small subset."""

from __future__ import annotations

import base64
import gc
import io
import json
import os
import re
import tempfile
import unicodedata
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from faster_whisper import BatchedInferencePipeline, WhisperModel
import numpy as np
from opencc import OpenCC


SUBSET_PATH = Path("/home/jupyter/asr_diverse_subset.json")
DATA_DIR = Path("/home/jupyter/advanced/asr")
RUNS_DIR = Path("/home/jupyter/asr_subset_runs")
DOCS_PATHS = [
    "/home/jupyter/nlp_documents",
    "/home/jupyter/nlp_push/documents",
]

BASE_DIR = Path("/home/jupyter/TuringersTilAI/asr")
MODELS = {
    "baseline": BASE_DIR / "whisper-finetuned-ct2",
    "orig": BASE_DIR / "whisper-orig-ct2",
    "en_ms": BASE_DIR / "whisper-en-ms-ct2",
    "ta": BASE_DIR / "whisper-ta-ct2",
    "tamil": BASE_DIR / "whisper-tamil-ct2",
    "medium": BASE_DIR / "whisper-medium-ct2",
}

LANG_SNAP = {"id": "ms", "yue": "zh", "nan": "zh", "zh_yue": "zh", "cmn": "zh"}

CORE_CLAIROS_TERMS = [
    "CGC", "PCE", "Haven", "Clairos", "Havenite", "Havenites",
    "Genesis Labs", "Cyanite Industries", "Renhwa Media",
    "Phyrexis Group", "Network Enterprises", "Zonnon",
    "Wampa Robotics", "Sharpsea Bloc", "Nyari Confederation",
    "Kashikari Hegemony", "Floodwall", "Phi Credits",
    "Conclave", "Opted", "Opting", "Somatic Augmentation",
    "Blackshore Accords", "Cordial Entente", "Cascade",
    "Tavenport", "Helix Tower", "Cape Tidak",
    "Sim Jiahong", "Sarento", "Mullin", "Voss",
    "CYPHER", "Edgedancers", "Fullwalkers",
    "Kestrelian", "Autarkist", "Megacorp",
]

SKIP_WORDS = {
    "The", "This", "These", "That", "They", "There", "What", "When",
    "Where", "While", "With", "From", "Into", "Upon", "After", "Before",
    "During", "Such", "Each", "All", "Any", "Not", "For", "But", "Was",
    "Were", "Has", "Had", "Been", "Are", "Can", "Will", "May", "Would",
    "Could", "Should", "Also", "Some", "Many", "Most", "More", "Less",
    "Both", "Only", "Even", "Just", "Than", "Then", "Here", "Much",
    "Full", "Date", "Same", "Type", "Name", "Time", "Term", "Year",
    "Data", "Case", "Area", "Code", "Rule", "Role", "Form", "Note",
    "Line", "List", "Item", "File", "Mode", "Unit", "Base", "Text",
    "Rate", "Plan", "Page", "Level", "Group", "Class", "Block", "Point",
    "State", "Value", "Stage", "Phase", "Range", "Scale", "Order",
    "Table", "Index", "Field", "Entry", "Score", "Count", "Track",
    "Model", "Check", "Test", "Main", "Word", "System", "Number",
    "Section", "Subject", "Reference", "Classification", "Distribution",
    "General", "Director", "Office", "Article", "Resolution", "Document",
    "Island", "Special", "Economic", "Zone", "Post", "North", "South",
    "East", "West", "Central", "Internal", "External", "Formal",
    "Public", "Open", "Close", "High", "Low", "New", "Old", "Current",
}

HALLUCINATION_RE = re.compile(
    r"^\s*(thank you\.?|thanks\.?|you\.?|\.\.\.|\u266a+|\.+|bye\.?|goodbye\.?|"
    r"subscribe\.?|like and subscribe\.?|see you next time\.?|"
    r"subtitles by\.?|caption by\.?|transcribed by\.?|"
    r"\[music\]|\[applause\]|\[laughter\]|\[silence\])\s*$",
    re.IGNORECASE,
)

def build_initial_prompt() -> str:
    extra_terms = []
    try:
        word_freq: Counter = Counter()
        for docs_path in DOCS_PATHS:
            if not os.path.exists(docs_path):
                continue
            for fname in os.listdir(docs_path):
                if not fname.endswith(".txt"):
                    continue
                try:
                    with open(os.path.join(docs_path, fname), encoding="utf-8", errors="ignore") as handle:
                        text = handle.read()
                    words = re.findall(r"\b[A-Z][a-z]{3,}\b", text)
                    word_freq.update(words)
                except Exception:
                    pass
        existing = {term.split()[0] for term in CORE_CLAIROS_TERMS}
        for word, count in word_freq.most_common(80):
            if count >= 30 and word not in SKIP_WORDS and word not in existing:
                extra_terms.append(word)
                existing.add(word)
    except Exception:
        pass
    all_terms = CORE_CLAIROS_TERMS + extra_terms[:15]
    return "Clairos cyberpunk world transcript. Proper nouns: " + ", ".join(all_terms[:45]) + "."


def is_mixed_tamil(text: str) -> bool:
    for ch in text:
        if ord(ch) <= 127:
            continue
        name = unicodedata.name(ch, "")
        if "TAMIL" not in name and "LATIN" not in name:
            return True
    return False


def normalize_for_script(text: str) -> tuple[int, int, int]:
    latin = chinese = tamil = 0
    for ch in text:
        o = ord(ch)
        if 0x4E00 <= o <= 0x9FFF:
            chinese += 1
        elif 0x0B80 <= o <= 0x0BFF:
            tamil += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin += 1
    return latin, chinese, tamil


def count_bengali(text: str) -> int:
    return sum(0x0980 <= ord(ch) <= 0x09FF for ch in text)


def mean_logprob(segments) -> float:
    vals = [getattr(seg, "avg_logprob", -10.0) for seg in segments]
    return sum(vals) / max(1, len(vals))


def normalize_wav_bytes(audio_bytes: bytes) -> bytes:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as src:
            n_channels = src.getnchannels()
            sampwidth = src.getsampwidth()
            framerate = src.getframerate()
            frames = src.readframes(src.getnframes())
        dtype_map = {1: np.uint8, 2: np.int16, 4: np.int32}
        if sampwidth not in dtype_map or not frames:
            return audio_bytes

        raw = np.frombuffer(frames, dtype=dtype_map[sampwidth]).astype(np.float32)
        if sampwidth == 1:
            raw = (raw - 128.0) / 128.0
        elif sampwidth == 2:
            raw = raw / 32768.0
        else:
            raw = raw / 2147483648.0

        if n_channels > 1:
            raw = raw.reshape(-1, n_channels).mean(axis=1)

        raw = raw - float(raw.mean())
        peak = float(np.max(np.abs(raw))) if raw.size else 0.0
        rms = float(np.sqrt(np.mean(raw * raw))) if raw.size else 0.0
        if peak <= 1e-6:
            return audio_bytes

        gain = min(4.0, 0.12 / max(rms, 1e-4))
        normalized = np.clip(raw * gain, -0.98, 0.98)
        pcm16 = (normalized * 32767.0).astype(np.int16)

        out = io.BytesIO()
        with wave.open(out, "wb") as dst:
            dst.setnchannels(1)
            dst.setsampwidth(2)
            dst.setframerate(framerate)
            dst.writeframes(pcm16.tobytes())
        return out.getvalue()
    except Exception:
        return audio_bytes


@dataclass
class Hypothesis:
    text: str
    language: str | None
    mean_logprob: float


class VariantRunner:
    def __init__(self) -> None:
        self.prompt = build_initial_prompt()
        self._cpu_pipes: dict[str, BatchedInferencePipeline] = {}
        self._gpu_pipe_name: str | None = None
        self._gpu_pipe: BatchedInferencePipeline | None = None
        self.zh_simplifier = OpenCC("t2s")

    def cpu_pipe(self, name: str) -> BatchedInferencePipeline:
        if name not in self._cpu_pipes:
            path = MODELS[name]
            self._cpu_pipes[name] = BatchedInferencePipeline(
                model=WhisperModel(str(path), device="cpu", compute_type="int8")
            )
        return self._cpu_pipes[name]

    def gpu_pipe(self, name: str) -> BatchedInferencePipeline:
        if self._gpu_pipe_name == name and self._gpu_pipe is not None:
            return self._gpu_pipe

        self._gpu_pipe = None
        self._gpu_pipe_name = None
        gc.collect()

        path = MODELS[name]
        self._gpu_pipe = BatchedInferencePipeline(
            model=WhisperModel(str(path), device="cuda", compute_type="int8_float16")
        )
        self._gpu_pipe_name = name
        return self._gpu_pipe

    def decode(self, pipe_name: str, wav_path: str, **kwargs) -> Hypothesis:
        segments, info = self.gpu_pipe(pipe_name).transcribe(
            wav_path,
            batch_size=16,
            beam_size=kwargs.pop("beam_size", 5),
            word_timestamps=False,
            initial_prompt=kwargs.pop("initial_prompt", self.prompt),
            condition_on_previous_text=kwargs.pop("condition_on_previous_text", False),
            **kwargs,
        )
        seg_list = list(segments)
        text = " ".join(seg.text.strip() for seg in seg_list if seg.text.strip() and not HALLUCINATION_RE.match(seg.text.strip())).strip()
        return Hypothesis(
            text=text,
            language=getattr(info, "language", None),
            mean_logprob=mean_logprob(seg_list),
        )

    def detect_lang(self, wav_path: str) -> str:
        _, info = self.cpu_pipe("medium").transcribe(
            wav_path,
            batch_size=16,
            beam_size=1,
            word_timestamps=False,
            initial_prompt=self.prompt,
            condition_on_previous_text=False,
        )
        return LANG_SNAP.get(info.language, info.language)

    def detect_lang_gpu(self, wav_path: str) -> str:
        _, info = self.gpu_pipe("medium").transcribe(
            wav_path,
            batch_size=16,
            beam_size=1,
            word_timestamps=False,
            initial_prompt=self.prompt,
            condition_on_previous_text=False,
        )
        return LANG_SNAP.get(info.language, info.language)

    def baseline(self, wav_path: str) -> str:
        return self.decode("baseline", wav_path).text

    def baseline_beam10(self, wav_path: str) -> str:
        return self.decode("baseline", wav_path, beam_size=10).text

    def no_prompt(self, wav_path: str) -> str:
        return self.decode("baseline", wav_path, initial_prompt=None).text

    def route_specialized(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang == "zh":
            return self.decode("baseline", wav_path, language="zh").text
        if lang == "ta":
            return self.decode("ta", wav_path).text
        if lang in {"en", "ms"}:
            return self.decode("en_ms", wav_path).text
        return self.decode("baseline", wav_path).text

    def route_ta_mixed_fallback(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang == "zh":
            return self.decode("baseline", wav_path, language="zh").text
        if lang == "ta":
            base = self.decode("baseline", wav_path)
            ta = self.decode("ta", wav_path)
            ta_mixed = is_mixed_tamil(ta.text)
            base_mixed = is_mixed_tamil(base.text)
            # Prefer the hypothesis that better preserves mixed-script Tamil.
            if ta_mixed and not base_mixed:
                return ta.text
            if base_mixed and not ta_mixed:
                return base.text
            return ta.text if ta.mean_logprob >= base.mean_logprob else base.text
        if lang in {"en", "ms"}:
            tuned = self.decode("en_ms", wav_path)
            base = self.decode("baseline", wav_path)
            return tuned.text if tuned.mean_logprob >= base.mean_logprob else base.text
        return self.decode("baseline", wav_path).text

    def dual_prompt_pick(self, wav_path: str) -> str:
        prompted = self.decode("baseline", wav_path)
        raw = self.decode("baseline", wav_path, initial_prompt=None)
        p_latin, p_zh, p_ta = normalize_for_script(prompted.text)
        r_latin, r_zh, r_ta = normalize_for_script(raw.text)
        if p_zh > 0 or r_zh > 0:
            if abs(p_zh - r_zh) >= 6:
                return prompted.text if p_zh > r_zh else raw.text
        if abs(prompted.mean_logprob - raw.mean_logprob) > 0.15:
            return prompted.text if prompted.mean_logprob > raw.mean_logprob else raw.text
        if (p_latin + p_ta) > (r_latin + r_ta) + 12:
            return prompted.text
        if (r_latin + r_ta) > (p_latin + p_ta) + 12:
            return raw.text
        return prompted.text

    def route_orig_en_ms(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang == "zh":
            return self.decode("baseline", wav_path, language="zh").text
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_ta_beam10(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang == "zh":
            return self.decode("baseline", wav_path, language="zh").text
        if lang in {"en", "ms"}:
            orig = self.decode("orig", wav_path)
            base = self.decode("baseline", wav_path)
            return orig.text if orig.mean_logprob >= base.mean_logprob else base.text
        if lang == "ta":
            base5 = self.decode("baseline", wav_path)
            base10 = self.decode("baseline", wav_path, beam_size=10)
            return base10.text if base10.mean_logprob >= base5.mean_logprob else base5.text
        return self.decode("baseline", wav_path).text

    def ta_beam10_detected(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang == "ta":
            return self.decode("baseline", wav_path, beam_size=10).text
        if lang == "zh":
            return self.decode("baseline", wav_path, language="zh").text
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_ta_pick(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang == "zh":
            return self.decode("baseline", wav_path, language="zh").text
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        if lang == "ta":
            base = self.decode("baseline", wav_path)
            ta = self.decode("ta", wav_path)
            ta_mixed = is_mixed_tamil(ta.text)
            base_mixed = is_mixed_tamil(base.text)
            if ta_mixed and not base_mixed:
                return ta.text
            if base_mixed and not ta_mixed:
                return base.text
            return ta.text if ta.mean_logprob >= base.mean_logprob else base.text
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_zh_pick(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        if lang == "ta":
            return self.decode("baseline", wav_path).text
        if lang == "zh":
            prompted = self.decode("baseline", wav_path, language="zh")
            raw = self.decode("baseline", wav_path, language="zh", initial_prompt=None)
            _, p_zh, _ = normalize_for_script(prompted.text)
            _, r_zh, _ = normalize_for_script(raw.text)
            if abs(p_zh - r_zh) >= 10:
                return prompted.text if p_zh > r_zh else raw.text
            return prompted.text if prompted.mean_logprob >= raw.mean_logprob else raw.text
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_ta_orig(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang in {"en", "ms", "ta"}:
            return self.decode("orig", wav_path).text
        if lang == "zh":
            return self.decode("baseline", wav_path, language="zh").text
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_ta_orig_pick(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        if lang == "zh":
            return self.decode("baseline", wav_path, language="zh").text
        if lang == "ta":
            base = self.decode("baseline", wav_path)
            orig = self.decode("orig", wav_path)
            base_mixed = is_mixed_tamil(base.text)
            orig_mixed = is_mixed_tamil(orig.text)
            if orig_mixed and not base_mixed:
                return orig.text
            if base_mixed and not orig_mixed:
                return base.text
            return orig.text if orig.mean_logprob >= base.mean_logprob else base.text
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_ta_noprompt_pick(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        if lang == "zh":
            return self.decode("baseline", wav_path, language="zh").text
        if lang == "ta":
            prompted = self.decode("baseline", wav_path)
            raw = self.decode("baseline", wav_path, initial_prompt=None)
            p_latin, _, p_ta = normalize_for_script(prompted.text)
            r_latin, _, r_ta = normalize_for_script(raw.text)
            p_bn = count_bengali(prompted.text)
            r_bn = count_bengali(raw.text)
            p_native = p_ta + p_bn
            r_native = r_ta + r_bn
            if r_native >= p_native + 8 and r_latin <= p_latin + 10:
                return raw.text
            if p_native >= r_native + 8 and p_latin <= r_latin + 10:
                return prompted.text
            if r_latin + 20 < p_latin and r_native >= p_native:
                return raw.text
            return raw.text if raw.mean_logprob >= prompted.mean_logprob + 0.1 else prompted.text
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_zh_simplify(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        if lang == "zh":
            hyp = self.decode("baseline", wav_path, language="zh").text
            return self.zh_simplifier.convert(hyp)
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_zh_simplify_gpu_detect(self, wav_path: str) -> str:
        lang = self.detect_lang_gpu(wav_path)
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        if lang == "zh":
            hyp = self.decode("baseline", wav_path, language="zh").text
            return self.zh_simplifier.convert(hyp)
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_zh_simplify_ta_noprompt_pick(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        if lang == "zh":
            hyp = self.decode("baseline", wav_path, language="zh").text
            return self.zh_simplifier.convert(hyp)
        if lang == "ta":
            prompted = self.decode("baseline", wav_path)
            raw = self.decode("baseline", wav_path, initial_prompt=None)
            p_latin, _, p_ta = normalize_for_script(prompted.text)
            r_latin, _, r_ta = normalize_for_script(raw.text)
            p_bn = count_bengali(prompted.text)
            r_bn = count_bengali(raw.text)
            p_native = p_ta + p_bn
            r_native = r_ta + r_bn
            if r_native >= p_native + 8 and r_latin <= p_latin + 10:
                return raw.text
            if p_native >= r_native + 8 and p_latin <= r_latin + 10:
                return prompted.text
            if r_latin + 20 < p_latin and r_native >= p_native:
                return raw.text
            return raw.text if raw.mean_logprob >= prompted.mean_logprob + 0.1 else prompted.text
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_zh_simplify_vad(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path, vad_filter=True).text
        if lang == "zh":
            hyp = self.decode("baseline", wav_path, language="zh", vad_filter=True).text
            return self.zh_simplifier.convert(hyp)
        return self.decode("baseline", wav_path, vad_filter=True).text

    def route_orig_en_ms_zh_simplify_zh_beam10(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        if lang == "zh":
            hyp = self.decode("baseline", wav_path, language="zh", beam_size=10).text
            return self.zh_simplifier.convert(hyp)
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_zh_simplify_zh_beam10_ta_noprompt_pick(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        if lang == "zh":
            hyp = self.decode("baseline", wav_path, language="zh", beam_size=10).text
            return self.zh_simplifier.convert(hyp)
        if lang == "ta":
            prompted = self.decode("baseline", wav_path)
            raw = self.decode("baseline", wav_path, initial_prompt=None)
            p_latin, _, p_ta = normalize_for_script(prompted.text)
            r_latin, _, r_ta = normalize_for_script(raw.text)
            p_bn = count_bengali(prompted.text)
            r_bn = count_bengali(raw.text)
            p_native = p_ta + p_bn
            r_native = r_ta + r_bn
            if r_native >= p_native + 8 and r_latin <= p_latin + 10:
                return raw.text
            if p_native >= r_native + 8 and p_latin <= r_latin + 10:
                return prompted.text
            if r_latin + 20 < p_latin and r_native >= p_native:
                return raw.text
            return raw.text if raw.mean_logprob >= prompted.mean_logprob + 0.1 else prompted.text
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_zh_simplify_zh_beam15(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang in {"en", "ms"}:
            return self.decode("orig", wav_path).text
        if lang == "zh":
            hyp = self.decode("baseline", wav_path, language="zh", beam_size=15).text
            return self.zh_simplifier.convert(hyp)
        return self.decode("baseline", wav_path).text

    def route_orig_en_ms_zh_simplify_zh_beam15_norm(self, wav_path: str) -> str:
        with open(wav_path, "rb") as handle:
            audio_bytes = normalize_wav_bytes(handle.read())
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            lang = self.detect_lang(tmp_path)
            if lang in {"en", "ms"}:
                return self.decode("orig", tmp_path).text
            if lang == "zh":
                hyp = self.decode("baseline", tmp_path, language="zh", beam_size=15).text
                return self.zh_simplifier.convert(hyp)
            return self.decode("baseline", tmp_path).text
        finally:
            os.unlink(tmp_path)

    def route_orig_en_ms_zh_simplify_zh_beam15_norm_non_en(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang == "en":
            return self.decode("orig", wav_path).text

        with open(wav_path, "rb") as handle:
            audio_bytes = normalize_wav_bytes(handle.read())
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            if lang == "ms":
                return self.decode("orig", tmp_path).text
            if lang == "zh":
                hyp = self.decode("baseline", tmp_path, language="zh", beam_size=15).text
                return self.zh_simplifier.convert(hyp)
            return self.decode("baseline", tmp_path).text
        finally:
            os.unlink(tmp_path)

    def route_orig_en_ms_zh_simplify_zh_beam15_norm_ms_zh(self, wav_path: str) -> str:
        lang = self.detect_lang(wav_path)
        if lang == "en":
            return self.decode("orig", wav_path).text
        if lang == "ta":
            return self.decode("baseline", wav_path).text

        with open(wav_path, "rb") as handle:
            audio_bytes = normalize_wav_bytes(handle.read())
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            if lang == "ms":
                return self.decode("orig", tmp_path).text
            if lang == "zh":
                hyp = self.decode("baseline", tmp_path, language="zh", beam_size=15).text
                return self.zh_simplifier.convert(hyp)
            return self.decode("baseline", wav_path).text
        finally:
            os.unlink(tmp_path)


def score_subset(items: list[dict], preds: list[str]) -> tuple[float, dict[str, float]]:
    mapping = {lang: {"hypothesis": [], "reference": []} for lang in ["english", "chinese", "malay", "tamil"]}
    for item, pred in zip(items, preds):
        mapping[item["language"]]["hypothesis"].append(pred)
        mapping[item["language"]]["reference"].append(item["transcript"])
    by_lang = {}
    for lang, spec in mapping.items():
        if lang == "chinese":
            by_lang[lang] = corpus_cer(spec["reference"], spec["hypothesis"])
        else:
            by_lang[lang] = corpus_wer(spec["reference"], spec["hypothesis"])
    score = 1 - sum(by_lang.values()) / 4
    return score, by_lang


def normalize_wer_text(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[-—–]", " ", text)
    text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split() if text else []


def normalize_cer_text(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[-—–]", "", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^\w]", "", text, flags=re.UNICODE)
    return list(text)


def edit_distance(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        curr = [i]
        for j, y in enumerate(b, start=1):
            cost = 0 if x == y else 1
            curr.append(min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            ))
        prev = curr
    return prev[-1]


def corpus_wer(refs: list[str], hyps: list[str]) -> float:
    ref_words = hyp_words = 0
    edits = 0
    for ref, hyp in zip(refs, hyps):
        r = normalize_wer_text(ref)
        h = normalize_wer_text(hyp)
        edits += edit_distance(r, h)
        ref_words += len(r)
        hyp_words += len(h)
    return edits / max(1, ref_words)


def corpus_cer(refs: list[str], hyps: list[str]) -> float:
    ref_chars = 0
    edits = 0
    for ref, hyp in zip(refs, hyps):
        r = normalize_cer_text(ref)
        h = normalize_cer_text(hyp)
        edits += edit_distance(r, h)
        ref_chars += len(r)
    return edits / max(1, ref_chars)


def evaluate(name: str) -> None:
    payload = json.loads(SUBSET_PATH.read_text(encoding="utf-8"))
    items = payload["items"]
    runner = VariantRunner()
    fn = getattr(runner, name)
    preds = []
    details = []
    for idx, item in enumerate(items, start=1):
        wav_path = str(DATA_DIR / item["audio"])
        pred = fn(wav_path)
        preds.append(pred)
        details.append({
            "audio": item["audio"],
            "language": item["language"],
            "reference": item["transcript"],
            "prediction": pred,
        })
        if idx % 8 == 0:
            print(f"{name}: {idx}/{len(items)}")
    score, by_lang = score_subset(items, preds)
    summary = {
        "variant": name,
        "score": score,
        "by_lang": by_lang,
        "subset_summary": payload["summary"],
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / f"{name}.json").write_text(
        json.dumps({"summary": summary, "details": details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=[
        "baseline",
        "baseline_beam10",
        "no_prompt",
        "route_specialized",
        "route_ta_mixed_fallback",
        "dual_prompt_pick",
        "route_orig_en_ms",
        "route_orig_en_ms_ta_beam10",
        "ta_beam10_detected",
        "route_orig_en_ms_ta_pick",
        "route_orig_en_ms_zh_pick",
        "route_orig_en_ms_ta_orig",
        "route_orig_en_ms_ta_orig_pick",
        "route_orig_en_ms_ta_noprompt_pick",
        "route_orig_en_ms_zh_simplify",
        "route_orig_en_ms_zh_simplify_gpu_detect",
        "route_orig_en_ms_zh_simplify_ta_noprompt_pick",
        "route_orig_en_ms_zh_simplify_vad",
        "route_orig_en_ms_zh_simplify_zh_beam10",
        "route_orig_en_ms_zh_simplify_zh_beam10_ta_noprompt_pick",
        "route_orig_en_ms_zh_simplify_zh_beam15",
        "route_orig_en_ms_zh_simplify_zh_beam15_norm",
        "route_orig_en_ms_zh_simplify_zh_beam15_norm_non_en",
        "route_orig_en_ms_zh_simplify_zh_beam15_norm_ms_zh",
    ])
    args = parser.parse_args()
    evaluate(args.variant)
