# DSTA BrainHack 2026 TIL-AI

Welcome to Team Turingers' repository for **DSTA BrainHack TIL-AI 2026**.
> **Public showcase note:** model weights, competition-provided data, generated artifacts, private handover notes, and VM-specific operational details are intentionally omitted from this repository. See [PUBLICATION_NOTE.md](PUBLICATION_NOTE.md).


This project showcases our work across a full-stack AI competition system: autonomous exploration, speech recognition, computer vision, retrieval QA, adversarial noising, and finals orchestration. The challenge was not only to build accurate models, but to package them into reliable offline services that could run together under competition constraints.

## Competition Achievement

We reached the **Semifinals** of DSTA BrainHack TIL-AI 2026, placing among the **top 20 teams in the Advanced Track**.

That result came from building and iterating on multiple AI systems in parallel, then integrating them into a containerized competition stack that could respond to real-time game events and mission batches.

## System Overview

| Track | What It Solves | Our Approach |
| --- | --- | --- |
| AE | Autonomous game-playing agent | RecurrentPPO LSTM policy with heuristic strategy baselines |
| ASR | Noisy multilingual speech transcription | Language-routed Whisper and MMS inference pipeline |
| CV | Object detection in images | YOLOv8 detector with high-resolution inference |
| NLP | Retrieval question answering | BM25Plus retrieval-only RAG system |
| Noise | Adversarial image noising | Lightweight passthrough-focused endpoint |
| Finals | End-to-end system orchestration | Async participant server dispatching to task containers |

The finals server connects to the competition server over WebSocket, handles per-step AE observations, ingests the NLP corpus, and dispatches ASR/CV/NLP/Noise mission batches concurrently to local model containers. Each task service exposes a FastAPI endpoint and is packaged as an isolated Docker image.

## Technical Deep Dive

### 1. Automatic Speech Recognition

**Challenge:** Transcribe noisy multilingual speech accurately while keeping inference fast enough for competition use.

**Our Approach:**

We built a routed ASR pipeline instead of relying on one model for every language.

- **Language identification:** A Whisper medium CTranslate2 model detects the language from the first few seconds of audio.
- **Model routing:** English and Malay are routed to a Whisper original model, Chinese is routed to a Whisper turbo model, and Tamil is routed to an MMS adapter.
- **Domain prompting:** The ASR prompt is seeded with Clairos-specific entities and proper nouns mined from the competition corpus.
- **Post-processing:** The pipeline filters common hallucination outputs and converts Chinese output to simplified Chinese.
- **Fine-tuning exploration:** The repo also includes a LoRA fine-tuning script for Whisper small, including adapter merging and CTranslate2 conversion.

**What we learned:** model routing and domain-aware prompting can matter as much as raw model size. A practical ASR system needs language handling, cleanup rules, and deployment-aware inference choices.

### 2. Computer Vision

**Challenge:** Detect and classify challenge objects in images with strong accuracy and practical latency.

**Our Approach:**

Our CV service uses a YOLOv8 large detector loaded from `best_yolo.pt`.

- **High-resolution inference:** Images are evaluated at `imgsz=1280` to preserve object detail.
- **GPU-aware serving:** The model uses CUDA when available, half precision inference, and agnostic NMS.
- **Detection tuning:** A low confidence threshold is used to preserve recall, with NMS controlling duplicate predictions.
- **Training pipeline:** The repo includes a staged training pipeline using progressive freezing, robust augmentation, and weight averaging across checkpoints.

**What we learned:** object detection performance came from the full training and deployment pipeline, not just the base model. Augmentation, staged fine-tuning, inference thresholds, and GPU settings all affected the final system.

### 3. Natural Language Processing

**Challenge:** Answer questions from a competition corpus quickly and accurately, including unanswerable questions.

**Our Approach:**

Our NLP solution intentionally uses a retrieval-only design: no LLM generator, no dense embedding reranker, and no external calls.

- **Sparse retrieval:** BM25Plus with Snowball stemming and stopword removal.
- **Document-aware chunking:** Documents are split into metadata/header chunks and body chunks, with titles carried into body chunks for context.
- **Identifier matching:** Hyphenated tokens such as document IDs, codes, and dates are preserved alongside normal word tokens.
- **Cross-document support:** The system returns the top 6 chunks while allowing at most 2 chunks per document.
- **Abstention calibration:** Low BM25 score, low vocabulary coverage, and real-world year markers are used to catch out-of-corpus questions.

Repo notes record a last-known NLP leaderboard context of approximately **0.816 accuracy** and **0.991 speed**, with local training analysis improving from **0.8953** to **0.9416** after retrieval changes.

**What we learned:** under strict latency constraints, a simple retrieval system with careful chunking and calibration can be more dependable than a heavier generative pipeline.

### 4. Autonomous Exploration

**Challenge:** Build an agent that can navigate a multi-agent game environment, collect useful tiles, avoid threats, and attack opponents.

**Our Approach:**

Our final AE serving path uses a recurrent reinforcement learning policy:

- **Policy:** RecurrentPPO with an LSTM policy.
- **Checkpoint:** `policy_435.zip`.
- **Observation:** A flattened 891-dimensional vector containing viewcone state, step, direction, bomb count, location, base location, and action mask.
- **State handling:** LSTM state persists across `/ae` calls and resets on `/reset` or a new round.
- **Known repo-backed result:** `policy_435.zip` was recorded in repo notes as a banked AE leaderboard score of **0.608**.

We also built a heuristic AE family for experimentation and fallback behavior. The heuristic manager performs local value iteration over the visible viewcone, applies shaped rewards for enemy bases, agents, missions, resources, bombs, and exploration, and includes anti-oscillation logic. Strategy profiles such as `siege_engineer`, `duelist_ambusher`, `nomad_forager`, and `phase_raider` were created to test behaviorally distinct opponents.

**What we learned:** reinforcement learning gave us a stronger submission path, while heuristic agents remained valuable for debugging, baselines, and understanding strategic failure modes.

### 5. Adversarial Noising

**Challenge:** Perturb images for the CV challenge while still satisfying the service contract.

**Our Approach:**

This track was intentionally deprioritized relative to AE, NLP, ASR, CV, and finals reliability. The current noising endpoint is lightweight and largely passthrough-focused.

**What we learned:** competition engineering is a prioritization problem. With limited time, we chose to invest more heavily in tracks and infrastructure where iteration was producing clearer score and reliability gains.

### 6. Server and Deployment

**Challenge:** Package all models into an offline, multi-container system that can run under finals conditions.

**Our Approach:**

- **Cloud development workflow:** We used GCP Workbench instances for training, Docker builds, local competition tests, and submissions.
- **Containerized services:** Each task runs as an independent Dockerized FastAPI service.
- **Async orchestration:** The finals participant server uses `asyncio` and `httpx` to dispatch mission batches while continuing to process game events.
- **WebSocket integration:** The participant server connects to the competition server, receives task messages, and sends results back in the expected format.
- **Health checks:** Docker Compose health checks ensure the stack only starts once required services are ready.
- **Offline-first design:** Models and dependencies are packaged into containers to avoid relying on external network access during evaluation.

**What we learned:** the model is only part of the submission. Reliability, startup behavior, health checks, request formats, batching, and failure handling are all part of the competitive system.

## Reflections and Key Learnings

- **Models are only half the story.** Strong models still need careful serving, batching, and integration to survive a timed competition environment.
- **Simple systems can win under constraints.** Our NLP pipeline stayed retrieval-only because speed, determinism, and calibration were more valuable than generation complexity.
- **Routing beats one-size-fits-all.** ASR improved by detecting language and choosing the best model path for each audio sample.
- **Hybrid thinking helps.** AE work benefited from both learned policies and interpretable heuristics.
- **MLOps mattered.** Docker, FastAPI, health checks, local test scripts, and clear handover notes made the system easier to iterate and submit.
- **Prioritization was necessary.** We learned to put effort where it most improved score, reliability, or learning value.

## Repository Guide

| Path | Purpose |
| --- | --- |
| `ae/` | AE policy serving, LSTM checkpoint selection, heuristic profiles |
| `asr/` | ASR inference service and Whisper LoRA training script |
| `cv/` | YOLOv8 inference service and CV training pipeline |
| `nlp/` | BM25Plus retrieval QA system and analysis tooling |
| `noise/` | Adversarial noising endpoint |
| `til-26-finals/` | Finals participant server, compose setup, and local competition test server |
| `train/` | AE training and benchmarking experiments |
| `test/` | Local task-level test utilities |

## Running the Project

Initialize submodules:

```bash
git submodule update --init
```

Install local development dependencies:

```bash
pip install -r requirements-dev.txt
```

Build, test, and submit an individual task on the competition workbench:

```bash
til build <task>
til test <task>
til submit <task>
```

For finals-style orchestration:

```bash
cd til-26-finals
bash finals.sh build finals --build_all
bash finals.sh test
bash finals.sh submit finals --submit_all
```

## License

Code in this repository is licensed under the MIT License.

