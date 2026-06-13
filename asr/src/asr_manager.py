"""Manages the ASR model."""

import io
import os
import re
import tempfile
import wave
from collections import Counter

import numpy as np
import torch
from faster_whisper import BatchedInferencePipeline, WhisperModel
from opencc import OpenCC
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

_MEDIUM_CT2 = "/workspace/whisper-medium-ct2"
_ORIG_CT2   = "/workspace/whisper-orig-ct2"
_TURBO_CT2  = "/workspace/whisper-turbo-ct2"
_MMS_PATH   = "/workspace/mms-1b-all"

_LID_SECONDS = 5

_LANG_SNAP = {"id": "ms", "yue": "zh", "nan": "zh", "zh_yue": "zh", "cmn": "zh"}

_DOCS_PATHS = [
    "/home/jupyter/nlp_documents",
    "/home/jupyter/nlp_push/documents",
]

_CORE_CLAIROS_TERMS = [
    "CGC", "PCE", "Haven", "Clairos", "Havenite", "Havenites",
    "Genesis Labs", "Cyanite Industries", "Renhwa Media", "Phyrexis Group",
    "Network Enterprises", "Zonnon", "Wampa Robotics", "Sharpsea Bloc",
    "Nyari Confederation", "Kashikari Hegemony", "Floodwall", "Phi Credits",
    "Conclave", "Opted", "Opting", "Somatic Augmentation", "Blackshore Accords",
    "Cordial Entente", "Cascade", "Tavenport", "Helix Tower", "Cape Tidak",
    "Sim Jiahong", "Sarento", "Mullin", "Voss", "CYPHER", "Edgedancers",
    "Fullwalkers", "Kestrelian", "Autarkist", "Megacorp",
]

_SKIP_WORDS = {
    "The", "This", "These", "That", "They", "There", "What", "When", "Where",
    "While", "With", "From", "Into", "Upon", "After", "Before", "During",
    "Such", "Each", "All", "Any", "Not", "For", "But", "Was", "Were", "Has",
    "Had", "Been", "Are", "Can", "Will", "May", "Would", "Could", "Should",
    "Also", "Some", "Many", "Most", "More", "Less", "Both", "Only", "Even",
    "Just", "Than", "Then", "Here", "Much", "Full", "Date", "Same", "Type",
    "Name", "Time", "Term", "Year", "Data", "Case", "Area", "Code", "Rule",
    "Role", "Form", "Note", "Line", "List", "Item", "File", "Mode", "Unit",
    "Base", "Text", "Rate", "Plan", "Page", "Level", "Group", "Class", "Block",
    "Point", "State", "Value", "Stage", "Phase", "Range", "Scale", "Order",
    "Table", "Index", "Field", "Entry", "Score", "Count", "Track", "Model",
    "Check", "Test", "Main", "Word", "System", "Number", "Section", "Subject",
    "Reference", "Classification", "Distribution", "General", "Director",
    "Office", "Article", "Resolution", "Document", "Island", "Special",
    "Economic", "Zone", "Post", "North", "South", "East", "West", "Central",
    "Internal", "External", "Formal", "Public", "Open", "Close", "High", "Low",
    "New", "Old", "Current", "Previous", "Next", "First", "Second", "Third",
    "Last", "Through", "Without", "Between", "Within", "Around", "Above",
    "Below", "Against", "Under", "Over", "About", "Inside", "Outside", "Since",
    "Unless", "Although", "Because", "Whether", "However", "Therefore",
    "Moreover", "Furthermore", "Additionally", "Nevertheless", "Otherwise",
    "Meanwhile", "Instead", "Rather", "Bureau", "Committee", "Council",
    "Division", "Directorate", "Operations", "Affairs", "Security", "Research",
    "Infrastructure", "Maritime", "Governance", "Services", "Standards",
    "Institute", "Studies", "Analysis", "Assessment", "Annex", "Prepared",
    "Corporation", "Republic", "Authority", "Officer", "Protocol",
    "Intelligence", "Compliance", "Sector", "Member", "Chief", "Executive",
    "Primary", "Status", "Senior", "Review", "Report", "Federal", "Annual",
    "Terminal", "Summary", "Engineering", "Command", "Framework", "Registry",
    "Safety", "Operational", "Coordination", "Legal", "Civic", "Incident",
    "Vessel", "Systems", "Board", "Financial", "Firms", "Councillor",
    "Standard", "Managing", "Communications", "Integration", "Technical",
    "Enforcement", "Personnel", "Strategic", "Secondary", "Project",
    "Leadership", "Following", "Inspection", "Option", "Port",
    "Administration", "Partners", "Active", "Minister", "Monitoring",
    "Facility", "Joint", "Environmental", "Original", "Issued", "Three",
    "Reactor", "Oversight", "Analyst", "Record", "Tower", "Transit", "Notes",
    "Schedule", "Logistics", "Revenue", "Prime", "Revision", "Cargo",
    "Appendix", "Period", "Team", "Cape", "Accession", "Author", "Overview",
}

_HALLUCINATION_RE = re.compile(
    r"^\s*(thank you\.?|thanks\.?|you\.?|\.\.\.|♪+|\.+|bye\.?|goodbye\.?|"
    r"subscribe\.?|like and subscribe\.?|see you next time\.?|"
    r"subtitles by\.?|caption by\.?|transcribed by\.?|"
    r"\[music\]|\[applause\]|\[laughter\]|\[silence\])\s*$",
    re.IGNORECASE,
)


def _build_initial_prompt() -> str:
    extra_terms = []
    try:
        word_freq: Counter = Counter()
        for docs_path in _DOCS_PATHS:
            if not os.path.exists(docs_path):
                continue
            for fname in os.listdir(docs_path):
                if not fname.endswith(".txt"):
                    continue
                try:
                    with open(os.path.join(docs_path, fname), encoding="utf-8", errors="ignore") as fh:
                        text = fh.read()
                    word_freq.update(re.findall(r"\b[A-Z][a-z]{3,}\b", text))
                except Exception:
                    pass
        existing = {term.split()[0] for term in _CORE_CLAIROS_TERMS}
        for word, count in word_freq.most_common(80):
            if count >= 30 and word not in _SKIP_WORDS and word not in existing:
                extra_terms.append(word)
                existing.add(word)
    except Exception:
        pass
    all_terms = _CORE_CLAIROS_TERMS + extra_terms[:15]
    return f"Clairos cyberpunk world transcript. Proper nouns: {', '.join(all_terms[:45])}."


def _mean_logprob(segments: list) -> float:
    vals = [getattr(seg, "avg_logprob", -10.0) for seg in segments]
    return sum(vals) / max(1, len(vals))


def _trim_wav(audio_bytes: bytes, seconds: float) -> bytes:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as src:
            sr = src.getframerate()
            ch = src.getnchannels()
            sw = src.getsampwidth()
            keep = min(src.getnframes(), int(seconds * sr))
            frames = src.readframes(keep)
        out = io.BytesIO()
        with wave.open(out, "wb") as dst:
            dst.setnchannels(ch)
            dst.setsampwidth(sw)
            dst.setframerate(sr)
            dst.writeframes(frames)
        return out.getvalue()
    except Exception:
        return audio_bytes


def _to_float32(audio_bytes: bytes):
    with wave.open(io.BytesIO(audio_bytes), "rb") as f:
        sr = f.getframerate()
        ch = f.getnchannels()
        sw = f.getsampwidth()
        frames = f.readframes(f.getnframes())
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(sw, np.int16)
    raw = np.frombuffer(frames, dtype=dtype).astype(np.float32)
    if sw == 1:
        raw = (raw - 128.0) / 128.0
    elif sw == 2:
        raw /= 32768.0
    else:
        raw /= 2147483648.0
    if ch > 1:
        raw = raw.reshape(-1, ch).mean(axis=1)
    return raw, sr


class ASRManager:

    def __init__(self):
        print("Loading Whisper medium (LID)...")
        self._detector = BatchedInferencePipeline(
            model=WhisperModel(_MEDIUM_CT2, device="cuda", compute_type="int8_float16")
        )
        print("Loading Whisper-orig (EN/MS)...")
        self._orig = BatchedInferencePipeline(
            model=WhisperModel(_ORIG_CT2, device="cuda", compute_type="int8_float16")
        )
        print("Loading Whisper-turbo (ZH)...")
        self._turbo = BatchedInferencePipeline(
            model=WhisperModel(_TURBO_CT2, device="cuda", compute_type="int8_float16")
        )
        print("Loading MMS-1b-all (TA)...")
        self._proc = Wav2Vec2Processor.from_pretrained(_MMS_PATH)
        self._mms = Wav2Vec2ForCTC.from_pretrained(
            _MMS_PATH, torch_dtype=torch.float16,
        ).to("cuda").eval()
        self._proc.tokenizer.set_target_lang("tam")
        self._mms.load_adapter("tam")

        self._initial_prompt = _build_initial_prompt()
        self._zh_simplifier = OpenCC("t2s")

    def _run_whisper(self, tmp_path: str, pipe: BatchedInferencePipeline, **kwargs) -> tuple[str, float]:
        segments, _ = pipe.transcribe(tmp_path, **kwargs)
        seg_list = list(segments)
        texts = [seg.text.strip() for seg in seg_list
                 if seg.text.strip() and not _HALLUCINATION_RE.match(seg.text.strip())]
        return " ".join(texts).strip(), _mean_logprob(seg_list)

    def _run_mms(self, audio_bytes: bytes) -> str:
        audio, sr = _to_float32(audio_bytes)
        if sr != 16000:
            import torchaudio
            audio = torchaudio.functional.resample(
                torch.tensor(audio).unsqueeze(0), sr, 16000
            ).squeeze(0).numpy()
        inputs = self._proc(
            audio.astype("float32"), sampling_rate=16000, return_tensors="pt"
        ).input_values.to("cuda").half()
        with torch.no_grad():
            logits = self._mms(inputs).logits
        pred_ids = torch.argmax(logits, dim=-1)
        return self._proc.decode(pred_ids[0])

    def asr(self, audio_bytes: bytes) -> str:
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
        lid_bytes = _trim_wav(audio_bytes, _LID_SECONDS)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=shm_dir) as f:
            f.write(lid_bytes)
            lid_path = f.name
        full_path = None
        try:
            _, info = self._detector.transcribe(
                lid_path, batch_size=16, beam_size=1,
                word_timestamps=False, condition_on_previous_text=False,
            )
            lang = _LANG_SNAP.get(info.language, info.language)

            if lang == "ta":
                return self._run_mms(audio_bytes)

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=shm_dir) as f:
                f.write(audio_bytes)
                full_path = f.name

            kwargs = dict(
                batch_size=16,
                beam_size=5,
                word_timestamps=False,
                initial_prompt=self._initial_prompt,
                condition_on_previous_text=False,
            )
            if lang == "zh":
                kwargs["language"] = "zh"
                kwargs["beam_size"] = 15

            pipe = self._orig if lang in {"en", "ms"} else self._turbo
            final_text, final_logprob = self._run_whisper(full_path, pipe, **kwargs)

            if lang == "zh" and final_logprob < -0.55:
                retry_kwargs = dict(kwargs)
                retry_kwargs["initial_prompt"] = None
                retry_text, retry_logprob = self._run_whisper(full_path, pipe, **retry_kwargs)
                if retry_logprob > final_logprob + 0.02:
                    final_text = retry_text

            if lang == "zh" and final_text:
                final_text = self._zh_simplifier.convert(final_text)

            return final_text
        except Exception:
            return ""
        finally:
            os.unlink(lid_path)
            if full_path and os.path.exists(full_path):
                os.unlink(full_path)
