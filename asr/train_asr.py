"""Fine-tune Whisper small on the TIL-AI ASR training data using LoRA.

LoRA trains only ~2M of 244M parameters, so it runs alongside the NLP
container with ~300 MB GPU instead of 3+ GB for full fine-tuning.

Usage (run on GCP instance, NOT inside Docker):
    python /home/jupyter/TuringersTilAI/asr/train_asr.py

Outputs a merged CTranslate2 model to /workspace/whisper-finetuned-ct2/.
"""

import json
import os
import random

import numpy as np
import soundfile as sf
import torch

DATA_DIR = "/home/jupyter/advanced/asr"
JSONL_PATH = os.path.join(DATA_DIR, "asr.jsonl")
HF_OUTPUT_DIR = "/home/jupyter/whisper-lora-merged"
CT2_OUTPUT_DIR = "/home/jupyter/whisper-finetuned-ct2"
BASE_MODEL_ID = "openai/whisper-small"

SAMPLING_RATE = 16_000
MAX_AUDIO_SECONDS = 28
BATCH_SIZE = 4
GRAD_ACCUM = 8               # effective batch = 32
NUM_EPOCHS = 1
LR = 1e-4
WARMUP_RATIO = 0.1           # 10% of optimizer steps used for warmup
EVAL_STEPS = 100             # eval every 100 raw batch steps
LORA_RANK = 32
LORA_ALPHA = 64
SEED = 42


def load_samples():
    samples = []
    with open(JSONL_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            fname = obj.get("audio", "")
            transcript = (obj.get("transcript") or "").strip()
            if not fname or not transcript:
                continue
            path = os.path.join(DATA_DIR, fname)
            if os.path.exists(path):
                samples.append({"path": path, "transcript": transcript})
    return samples


class WhisperDataset(torch.utils.data.Dataset):
    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        try:
            audio, sr = sf.read(s["path"])
            if sr != SAMPLING_RATE:
                import librosa
                audio = librosa.resample(
                    audio.astype("float32"), orig_sr=sr, target_sr=SAMPLING_RATE
                )
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = audio[: MAX_AUDIO_SECONDS * SAMPLING_RATE].astype("float32")
        except Exception:
            audio = np.zeros(SAMPLING_RATE, dtype="float32")

        features = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLING_RATE, return_tensors="pt"
        ).input_features[0]

        label_ids = self.processor.tokenizer(
            s["transcript"], return_tensors="pt",
            truncation=True, max_length=448,
        ).input_ids[0].clone()
        label_ids[label_ids == self.processor.tokenizer.pad_token_id] = -100

        return {"input_features": features, "labels": label_ids}


def collate_fn(batch):
    input_features = torch.stack([b["input_features"] for b in batch])
    max_len = max(b["labels"].shape[0] for b in batch)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        labels[i, : b["labels"].shape[0]] = b["labels"]
    return {"input_features": input_features, "labels": labels}


def train():
    from transformers import (
        WhisperProcessor,
        WhisperForConditionalGeneration,
        get_linear_schedule_with_warmup,
    )
    from peft import LoraConfig, get_peft_model, TaskType

    random.seed(SEED)
    torch.manual_seed(SEED)

    print("Loading training data...")
    samples = load_samples()
    print(f"Loaded {len(samples)} samples")
    if not samples:
        print("ERROR: No samples found.")
        return

    random.shuffle(samples)
    split = int(len(samples) * 0.9)
    train_samples, eval_samples = samples[:split], samples[split:]
    print(f"Train: {len(train_samples)}, Eval: {len(eval_samples)}")

    print(f"Loading base model: {BASE_MODEL_ID}")
    processor = WhisperProcessor.from_pretrained(BASE_MODEL_ID)
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_ID)

    lora_cfg = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    model = model.to(device)

    train_ds = WhisperDataset(train_samples, processor)
    eval_ds = WhisperDataset(eval_samples, processor)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )
    eval_loader = torch.utils.data.DataLoader(
        eval_ds, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    steps_per_epoch = len(train_samples) // BATCH_SIZE
    max_steps = steps_per_epoch * NUM_EPOCHS
    total_opt_steps = max_steps // GRAD_ACCUM
    warmup_opt_steps = max(1, int(total_opt_steps * WARMUP_RATIO))
    print(f"1 epoch = {steps_per_epoch} steps, {total_opt_steps} optimizer updates, {warmup_opt_steps} warmup")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_opt_steps, num_training_steps=total_opt_steps,
    )
    scaler = torch.amp.GradScaler("cuda")

    model.train()
    global_step, accum_loss, best_eval_loss = 0, 0.0, float("inf")

    def _make_decoder_input_ids(labels, start_token_id, pad_token_id):
        """Shift labels right to build decoder_input_ids.

        Avoids PEFT + Whisper 'multiple values for input_ids' error caused
        by the LoRA-wrapped decoder receiving input_ids from two places.
        """
        ids = labels.clone()
        ids[ids == -100] = pad_token_id
        bos = torch.full(
            (ids.size(0), 1), start_token_id, dtype=torch.long, device=ids.device
        )
        return torch.cat([bos, ids[:, :-1]], dim=1)

    print(f"Starting LoRA training ({max_steps} steps, {NUM_EPOCHS} epoch)...")
    while global_step < max_steps:
        for batch in train_loader:
            if global_step >= max_steps:
                break

            features = batch["input_features"].to(device)
            labels = batch["labels"].to(device)
            decoder_input_ids = _make_decoder_input_ids(
                labels,
                model.config.decoder_start_token_id,
                model.config.pad_token_id,
            )

            with torch.amp.autocast("cuda"):
                # Call WhisperForConditionalGeneration directly, bypassing
                # PEFT's forward wrapper which conflicts with WhisperDecoder.
                out = model.base_model.model(
                    input_features=features,
                    decoder_input_ids=decoder_input_ids,
                    labels=labels,
                )
                loss = out.loss / GRAD_ACCUM

            scaler.scale(loss).backward()
            accum_loss += loss.item()

            if (global_step + 1) % GRAD_ACCUM == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            global_step += 1

            if global_step % 50 == 0:
                print(f"Step {global_step}/{max_steps}  loss={accum_loss:.4f}")
                accum_loss = 0.0

            if global_step % EVAL_STEPS == 0:
                model.eval()
                eval_loss = 0.0
                with torch.no_grad():
                    for eb in eval_loader:
                        el = eb["labels"].to(device)
                        with torch.amp.autocast("cuda"):
                            ev = model.base_model.model(
                                input_features=eb["input_features"].to(device),
                                decoder_input_ids=_make_decoder_input_ids(
                                    el,
                                    model.config.decoder_start_token_id,
                                    model.config.pad_token_id,
                                ),
                                labels=el,
                            )
                        eval_loss += ev.loss.item()
                eval_loss /= len(eval_loader)
                print(f"  eval_loss={eval_loss:.4f}")
                model.train()

                if eval_loss < best_eval_loss:
                    best_eval_loss = eval_loss
                    print(f"  Saving best LoRA adapter (eval_loss={eval_loss:.4f})")
                    model.save_pretrained("/home/jupyter/whisper-lora-best")
                    processor.save_pretrained("/home/jupyter/whisper-lora-best")

    print("Training complete. Merging LoRA weights into base model...")
    merged = model.merge_and_unload()
    merged.save_pretrained(HF_OUTPUT_DIR)
    processor.save_pretrained(HF_OUTPUT_DIR)
    print(f"Merged model saved to {HF_OUTPUT_DIR}")

    print(f"Converting to CTranslate2 → {CT2_OUTPUT_DIR}")
    os.makedirs(CT2_OUTPUT_DIR, exist_ok=True)
    ret = os.system(
        f"ct2-transformers-converter --model {HF_OUTPUT_DIR} "
        f"--output_dir {CT2_OUTPUT_DIR} --quantization float16 --force"
    )
    if ret == 0:
        print("Done! CTranslate2 model at:", CT2_OUTPUT_DIR)
    else:
        print("ct2 conversion failed with return code", ret)


if __name__ == "__main__":
    train()
