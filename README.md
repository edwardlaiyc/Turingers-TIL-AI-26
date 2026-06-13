# DSTA BrainHack 2026 TIL-AI

<p align="center">
  <img src="assets/brainhack_visual.png" alt="DSTA BrainHack 2026 TIL-AI" width="760">
</p>

Welcome to our public showcase for **DSTA BrainHack TIL-AI 2026**.

This project documents how we approached a full-stack AI competition system spanning autonomous exploration, speech recognition, computer vision, retrieval QA, adversarial noising, and finals orchestration. The challenge was not only to build accurate models, but to package them as reliable offline services that could run together under time and resource constraints.

## Competition Achievement

We reached the **Semifinals** of DSTA BrainHack TIL-AI 2026 in the Advanced Track.

The result came from iterating on multiple AI systems in parallel, then integrating them into a containerized stack that could respond to real-time game events and mission batches.

## System Overview

| Track | Problem | Public Showcase Contents |
| --- | --- | --- |
| AE | Autonomous game-playing agent | Recurrent policy serving path, heuristic baselines, strategy profiles |
| ASR | Noisy multilingual speech transcription | Language-routed inference service and fine-tuning script |
| CV | Object detection in images | YOLOv8 serving code and deployment-facing inference settings |
| NLP | Retrieval question answering | BM25Plus retrieval-only QA pipeline and analysis tools |
| Noise | Adversarial image noising | Lightweight passthrough baseline service |
| Finals | Multi-service competition orchestration | Async participant server and local task dispatch code |

Each task service exposes a FastAPI endpoint and is packaged as an isolated Docker image. The finals participant server connects to the competition server over WebSocket, handles per-step AE observations, ingests the NLP corpus, and dispatches ASR/CV/NLP/Noise mission batches concurrently to local model containers.

## Technical Deep Dive

### 1. Automatic Speech Recognition

**Challenge:** Transcribe noisy multilingual speech accurately while keeping inference fast enough for competition use.

**Our Methodology:**

We built a routed ASR pipeline instead of relying on one model for every language.

- **Language identification:** A CTranslate2 Whisper model detects the language from the first few seconds of audio.
- **Model routing:** Different language families are routed to the model path that performed best for that language during experimentation.
- **Domain prompting:** The ASR prompt is seeded with domain-specific entities and proper nouns observed during competition preparation.
- **Post-processing:** The pipeline filters common hallucination patterns and normalizes Chinese output to simplified Chinese.
- **Fine-tuning exploration:** The repo includes a LoRA fine-tuning script for Whisper small, including adapter merging and CTranslate2 conversion.

**Key technique:** treat multilingual ASR as a routing and cleanup problem, not only a model-selection problem.

### 2. Computer Vision

**Challenge:** Detect and classify challenge objects in images with strong recall while preserving practical latency.

**Our Methodology:**

Our serving path uses a YOLOv8 detector with deployment-oriented inference settings.

- **High-resolution inference:** Images are evaluated at a larger input size to preserve small-object detail.
- **GPU-aware serving:** The model uses CUDA when available, half precision inference, and agnostic NMS.
- **Recall-oriented thresholding:** A lower confidence threshold keeps candidate detections alive, with NMS controlling duplicates.
- **Training workflow:** In the private competition repo, the model was selected through staged fine-tuning, augmentation experiments, checkpoint comparison, and weight-selection validation.

**Key technique:** object detection performance came from the full training and serving pipeline, not just the base detector.

### 3. Natural Language Processing

**Challenge:** Answer questions from a provided corpus quickly and accurately, including questions that should be rejected as unanswerable.

**Our Methodology:**

Our NLP solution intentionally uses a retrieval-only design: no LLM generator, no dense embedding reranker, and no external calls.

- **Sparse retrieval:** BM25Plus with Snowball stemming and stopword removal.
- **Document-aware chunking:** Documents are split into metadata/header chunks and body chunks, with titles carried into body chunks for context.
- **Identifier matching:** Hyphenated IDs, codes, and dates are preserved alongside normal tokenized forms.
- **Cross-document support:** The retriever can return multiple chunks while capping how many come from the same document.
- **Abstention calibration:** Low retrieval score, low vocabulary coverage, and real-world year markers are used to catch out-of-corpus questions.

**Key technique:** under strict latency constraints, a calibrated sparse retrieval system can be more dependable than a heavier generative RAG stack.

### 4. Autonomous Exploration

**Challenge:** Build an agent that can navigate a multi-agent game environment, collect useful tiles, avoid threats, and attack opponents.

**Our Methodology:**

Our final AE serving path supported both a learned recurrent policy and heuristic strategy profiles.

- **Recurrent policy path:** The private submission served a RecurrentPPO LSTM checkpoint with persistent hidden state across `/ae` calls.
- **Observation design:** The serving layer flattens game state into a fixed-width vector including viewcone state, step, direction, bomb count, location, base location, and action mask.
- **State handling:** LSTM state resets on `/reset` or at the start of a new round.
- **Heuristic baselines:** The public repo includes local value-based planning logic over the visible viewcone.
- **Personality profiles:** Profiles such as `siege_engineer`, `duelist_ambusher`, `nomad_forager`, and `phase_raider` were used to test behaviorally distinct opponents and fallback strategies.

**Key technique:** learned policies were useful for the strongest submission path, while heuristic agents remained valuable for debugging, stress testing, and training-opponent diversity.

### 5. Adversarial Noising

**Challenge:** Perturb images for the CV challenge while still satisfying the service contract.

**Our Methodology:**

This track was intentionally deprioritized relative to AE, NLP, ASR, CV, and finals reliability. The public endpoint is a lightweight passthrough baseline that preserves request/response correctness.

**Key technique:** competition engineering requires prioritization. We invested most heavily in tracks where iteration was producing clearer score and reliability gains.

### 6. Finals Orchestration

**Challenge:** Package all task models into an offline, multi-container system that can run under finals conditions.

**Our Methodology:**

- **Containerized services:** Each task runs as an independent Dockerized FastAPI service.
- **Async dispatch:** The finals participant server uses `asyncio` and `httpx` to dispatch mission batches without blocking the AE event loop.
- **WebSocket integration:** The participant server listens for competition messages and sends results back in the expected format.
- **Corpus lifecycle:** The NLP corpus is ingested once, then polled until the retrieval index is ready.
- **Offline-first design:** Competition submissions were built to avoid relying on external network access during evaluation.

**Key technique:** reliability, startup behavior, batching, health checks, and failure handling mattered as much as model quality.

## Reflections

### Models are only half the system

Strong model choices did not automatically produce strong submissions. Each model still had to start reliably, accept the competition request format, batch inputs correctly, return valid JSON, and stay within runtime constraints. The biggest practical lesson was that model quality and service reliability have to be developed together.

For example, ASR and CV both depended on heavy model stacks, but the submitted system also needed predictable startup, GPU-aware inference, and clean request handling. The finals server reinforced the same lesson at a larger scale: even a good per-track model can fail the overall mission if orchestration, health checks, or response formatting are brittle.

### Simple systems can be strong under constraints

The NLP track was the clearest example. A retrieval-only BM25Plus system gave us speed, determinism, and controllable failure behavior. Instead of adding a generator or dense reranker by default, we focused on chunking, tokenization, document caps, and abstention calibration.

That made the system easier to reason about. When it failed, we could inspect retrieved chunks, token overlap, score thresholds, and document selection directly. Under competition constraints, that observability was more valuable than a heavier black-box pipeline.

### Routing beats one-size-fits-all

ASR improved when we stopped treating multilingual transcription as a single-model problem. Different languages and noise patterns needed different handling, so we added language detection, routed inference, domain prompting, and cleanup rules.

The broader lesson is that a small amount of task-specific routing can be more effective than simply scaling one model. This also showed up in AE, where heuristic profiles exposed different behaviors and failure modes that a single baseline opponent would not reveal.

### Hybrid systems are practical

AE benefited from both reinforcement learning and hand-built heuristics. The recurrent policy gave us the learned behavior path, while heuristic agents gave us debuggable baselines, fallback behavior, and opponent diversity for experimentation.

The heuristics were not just a weaker alternative. They made it easier to understand what the learned policy was failing to do, test tactical ideas quickly, and create behaviorally distinct opponents. That made the overall iteration loop faster.

### Deployment constraints shape model design

The competition setting pushed us toward offline-first, containerized services. That affected model choices, dependency choices, and inference paths. A method that looked attractive in a notebook was not always worth using if it made the Docker image fragile, slowed startup, or introduced network assumptions.

This was especially important for finals orchestration. The system had to handle AE step messages, mission batches, corpus ingestion, and concurrent task dispatch without blocking the whole stack. Engineering the serving layer was part of the ML solution, not just packaging around it.

### Prioritization mattered

We could not optimize every track equally. Noise was intentionally kept as a lightweight baseline while we spent more time on AE, ASR, CV, NLP, and finals reliability. That was a deliberate competition tradeoff: focus effort where each iteration had the clearest chance of improving the final outcome.

The main takeaway was that competition engineering is not only about maximizing each component in isolation. It is about choosing the next most valuable improvement across accuracy, latency, reliability, and integration risk.

## What Is Omitted

The private competition repository contained assets that should not be published:

- model checkpoints and trained weights
- competition-provided datasets and corpora
- generated outputs and local experiment artifacts
- VM-specific handover notes and submission workflows
- private submodules and local test competition infrastructure

Where those assets are referenced by code, this public repo keeps the surrounding implementation to show the serving and integration approach, but the exact private artifacts are not included.

## Repository Guide

| Path | Purpose |
| --- | --- |
| `ae/` | AE serving code, heuristic planner, and strategy profiles |
| `asr/` | ASR inference service, routing logic, and Whisper LoRA training script |
| `cv/` | YOLOv8 inference service and deployment-facing detector settings |
| `nlp/` | BM25Plus retrieval QA system and local analysis tooling |
| `noise/` | Passthrough noising endpoint that satisfies the task interface |
| `finals/` | Async participant server and task-container dispatch code |
| `scripts/` | Local NLP calibration/reporting helpers |
| `test/` | Task-level test utilities adapted from the competition interface |

## Running Selected Components

This public repo is not intended to reproduce the exact submitted containers without the private assets. Components that do not require omitted weights can still be inspected, tested for syntax, or adapted.

Install development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run a syntax check:

```bash
python -m compileall -q ae asr cv finals nlp noise scripts test
```

To run model-backed services, restore equivalent local model assets at the paths expected by each service, such as the CV detector checkpoint or AE policy checkpoint.

## License

Code in this repository is licensed under the MIT License.
