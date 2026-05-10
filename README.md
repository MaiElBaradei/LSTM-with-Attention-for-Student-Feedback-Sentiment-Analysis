# LSTM with Attention for Student Feedback Sentiment Analysis

A production-ready implementation of a **Bidirectional LSTM (BiLSTM) classifier with Bahdanau (additive) attention** for sentiment analysis of student course feedback. The model reads a free-text comment and predicts whether the sentiment is **Negative** (rating 1–2) or **Positive** (rating 4–5), while producing per-token attention weights that explain *which words most influenced the decision*.

The project is structured as a full ML engineering stack: a Python package for model development, a training CLI with experiment tracking via a self-hosted **Weights & Biases** server, a **FastAPI** inference server with a browser UI, and deployment manifests for **Docker Compose** and **bare-metal Kubernetes (kubeadm)**.

---

## Table of Contents

1. [Project Motivation](#1-project-motivation)
2. [Architecture Overview](#2-architecture-overview)
3. [Repository Structure](#3-repository-structure)
4. [Installation](#4-installation)
5. [Dataset](#5-dataset)
6. [Training](#6-training)
   - [Embedding Modes](#61-embedding-modes)
   - [All CLI Flags](#62-all-cli-flags)
   - [Recommended Runs](#63-recommended-runs)
7. [Model Details](#7-model-details)
   - [Bahdanau Attention](#71-bahdanau-attention)
   - [Class-Weighted Loss](#72-class-weighted-loss)
   - [Regularisation Strategy](#73-regularisation-strategy)
8. [Experiment Tracking — Weights & Biases](#8-experiment-tracking--weights--biases)
9. [Inference Server](#9-inference-server)
   - [Browser UI](#91-browser-ui)
   - [REST API](#92-rest-api)
10. [Docker](#10-docker)
    - [Training Container](#101-training-container)
    - [Serving Container](#102-serving-container)
    - [Full Stack with Docker Compose](#103-full-stack-with-docker-compose)
11. [Kubernetes — kubeadm Bare-Metal](#11-kubernetes--kubeadm-bare-metal)
12. [Configuration Reference](#12-configuration-reference)
13. [Visualisations](#13-visualisations)
14. [Development](#14-development)

---

## 1. Project Motivation

Universities collect large volumes of free-text feedback from students after each course. Manual review is slow and inconsistent; automated sentiment classification enables fast, consistent, scalable triage. Unlike a simple bag-of-words classifier, the attention mechanism in this model highlights *which words* drove the prediction — making the output interpretable and useful for course coordinators who want to understand *why* a comment was flagged as negative.

Key design goals:

- **Interpretability** — Bahdanau attention weights are returned alongside every prediction so the end-user can see the evidence.
- **Robustness to class imbalance** — Student feedback datasets are typically 3–4× more positive than negative; inverse-frequency class weighting is applied automatically.
- **Pluggable embeddings** — The same BiLSTM architecture supports three embedding strategies (random, GloVe, LLM) without changing any model code.
- **Production readiness** — A FastAPI server, Docker images, and Kubernetes manifests are included so the trained model can be served in any environment.

---

## 2. Architecture Overview

```
Raw text
   │
   ▼
┌─────────────────────────────────┐
│  Text Preprocessor              │
│  • Unicode NFKC normalisation   │
│  • HTML / URL stripping         │
│  • Repeated-char collapsing     │
│  • Whitespace normalisation     │
│  • "No comment" row filtering   │
│  • Vocabulary (min_freq=2)      │
└──────────────┬──────────────────┘
               │  token indices  (B, T)
               ▼
┌─────────────────────────────────┐
│  Embedding Layer                │
│  ① Random trainable table       │
│  ② GloVe pre-trained (frozen    │
│     or fine-tuned)              │
│  ③ LLM contextual hidden states │
│     (BERT / RoBERTa / …)        │
└──────────────┬──────────────────┘
               │  (B, T, D)
               ▼
┌─────────────────────────────────┐
│  Dropout (embed_drop)           │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Bidirectional LSTM             │
│  • num_layers stacked           │
│  • pack_padded_sequence         │
│  • inter-layer dropout          │
│  Output: (B, T, 2H)             │
│  Final hidden: h_n[-2], h_n[-1] │
└──────────┬──────────────────────┘
           │  encoder outputs (B,T,2H)
           │  query = cat(fwd,bwd) (B,2H)
           ▼
┌─────────────────────────────────┐
│  Bahdanau Attention             │
│  score = vᵀ tanh(W1·h + W2·s)  │
│  α     = softmax(score)         │
│  ctx   = Σ αⱼ · hⱼ             │
│  Output: context (B,2H)         │
│          alpha   (B,T)          │
└──────────┬──────────────────────┘
           │  context vector (B, 2H)
           ▼
┌─────────────────────────────────┐
│  Dropout  →  Linear             │
│  Output: logits (B, num_classes)│
└─────────────────────────────────┘
```

When `use_attention=False` the context vector is replaced by the concatenated final forward+backward LSTM hidden state — useful as an ablation baseline.

---

## 3. Repository Structure

```
.
├── bilstm_attention/               # Core Python package
│   ├── config.py                   # Dataclass with every hyper-parameter
│   ├── embeddings/
│   │   ├── glove.py                # GloVe loader + embedding matrix builder
│   │   └── llm_embeddings.py       # HuggingFace wrapper + pre-compute cache
│   ├── model/
│   │   ├── attention.py            # BaseAttention ABC + BahdanauAttention
│   │   └── bilstm.py               # BiLSTMClassifier (all embedding modes)
│   ├── preprocessing/
│   │   ├── tokenizer.py            # Vocabulary + TextPreprocessor
│   │   └── dataset.py              # FeedbackDataset, collate_fn, create_dataloaders
│   ├── training/
│   │   └── trainer.py              # Trainer: fit, evaluate, predict, checkpointing
│   └── visualization/
│       └── attention_viz.py        # Heatmap, word cloud, training history plots
│
├── serve/                          # FastAPI inference server
│   ├── app.py                      # Endpoints + browser UI
│   └── loader.py                   # Checkpoint + preprocessor loading
│
├── train.py                        # Training entry point (CLI)
│
├── Dockerfile                      # CUDA training image
├── Dockerfile.serve                # CPU-only serving image
├── docker-compose.yml              # trainer + W&B server + serve
├── .dockerignore
├── .env.example                    # WANDB_API_KEY template
│
├── k8s/
│   ├── pv-kubeadm.yaml             # Local PV with node affinity (bare-metal)
│   ├── deployment.yaml             # Deployment + PVC (pinned to compute node)
│   └── service.yaml                # NodePort:30800
│
├── pyproject.toml                  # Build config + all dependency groups
└── setup.py
```

---

## 4. Installation

### Requirements

- Python ≥ 3.12
- PyTorch ≥ 2.2 (CUDA recommended for training)
- For the serving container only: CPU-only PyTorch is installed automatically

### Local install (training + serving)

```bash
# Clone the repository
git clone <repo-url>
cd LSTM-with-Attention-for-Student-Feedback-Sentiment-Analysis

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install core dependencies
pip install -e .

# Optional — GloVe path needs no extra deps (plain text file)
# Optional — LLM embeddings (BERT / RoBERTa)
pip install -e ".[llm]"

# Optional — richer visualisations + word cloud
pip install -e ".[viz]"

# Optional — inference server
pip install -e ".[serve]"
```

---

## 5. Dataset

The project is designed around the **Mendeley Student Feedback dataset** (20 000 rows, star ratings 1–5 with free-text comments).  The dataset is downloaded automatically the first time `train.py` runs.

### Label binarisation

| Star rating | Meaning | Binary label |
|---|---|---|
| 1, 2 | Clear negative | 0 — Negative |
| 3 | Neutral — **excluded** | dropped |
| 4, 5 | Clear positive | 1 — Positive |

Neutral (3-star) reviews are excluded to ensure clean signal in both classes.  After dropping neutrals and rows containing placeholder comments ("no comments", "N/A", "—", etc.) roughly **18 100 rows** remain.

### Class balance (typical)

| Class | Count | Share |
|---|---|---|
| Negative | ~4 000 | ~22 % |
| Positive | ~14 000 | ~78 % |

The 1:3.5 imbalance is handled automatically via [class-weighted loss](#72-class-weighted-loss).

### Data pipeline

```
raw CSV
  │
  ├─ drop rows where rating is NaN or out of [1,5]
  ├─ drop rating == 3  (neutral)
  ├─ binarise  (<3 → 0,  >3 → 1)
  ├─ fillna("") + cast to str
  ├─ drop "no comment" placeholders  (regex match)
  ├─ Unicode NFKC + whitespace normalisation
  ├─ drop remaining empty rows
  │
  ├─ stratified train / val / test split
  │     test_size=0.20,  val_size=0.10  (of total)
  │
  ├─ fit Vocabulary on train split only   ← no leakage
  └─ pad / truncate to max_seq_len=256
```

---

## 6. Training

### 6.1 Embedding Modes

Three embedding strategies are available, selectable via `--embedding_type`.

#### `random` (default)

A randomly-initialised `nn.Embedding` table that is learned entirely from the training data alongside the BiLSTM weights.  Fast and requires no external files.

```bash
python train.py
```

#### `glove`

The embedding table is initialised from a pre-trained **GloVe** file.  If no GloVe file is on disk, the full `glove.6B.zip` (~822 MB) is downloaded automatically from Stanford NLP.  Unknown words receive small random vectors; the PAD token is always zero.

```bash
# Use GloVe 200-dimensional vectors (recommended)
python train.py \
  --embedding_type glove \
  --glove_path data/glove.6B.200d.txt \
  --embedding_dim 200 \
  --freeze_embeddings        # freeze: fewer trainable params, less overfitting
```

Coverage is printed at startup, e.g. `GloVe coverage: 6577/6920 tokens (95.0%)`.

#### `llm`

Token-level hidden states are extracted from a **HuggingFace transformer** (default: `bert-base-uncased`) and fed directly into the BiLSTM, replacing the embedding layer.  The transformer weights are never updated (frozen feature extractor).  Embeddings for all splits are pre-computed and cached in RAM before training begins, so subsequent epochs are fast.

```bash
python train.py \
  --embedding_type llm \
  --llm_model bert-base-uncased \
  --llm_layer -1             # -1 = last hidden layer
```

> **Note**: LLM inference requires `pip install -e ".[llm]"`.  The serving container does **not** support LLM checkpoints — re-train with `random` or `glove` if you want to deploy the inference server.

---

### 6.2 All CLI Flags

```
Data
  --data_path PATH          CSV file to load                    [data/data.csv]
  --text_col NAME           Column containing the text          [comments]
  --label_col NAME          Column containing the rating        [star_rating]
  --label_names A,B         Comma-separated class names         [Negative,Positive]
  --max_seq_len INT         Maximum token sequence length       [256]
  --test_size FLOAT         Fraction held out for test          [0.2]
  --val_size FLOAT          Fraction held out for validation    [0.1]
  --seed INT                Random seed for splits              [42]

Embedding
  --embedding_type STR      random | glove | llm                [random]
  --embedding_dim INT       Embedding dimensionality            [100]
  --glove_path PATH         Path to GloVe .txt file             [None → auto-download]
  --llm_model STR           HuggingFace model name              [bert-base-uncased]
  --llm_layer INT           Transformer layer to extract        [-1]
  --freeze_embeddings       Freeze the embedding table          [False]
  --no-freeze_embeddings

Model
  --hidden_size INT         LSTM hidden units per direction     [128]
  --num_layers INT          Stacked LSTM layers                 [2]
  --dropout FLOAT           Dropout rate (embed + LSTM + head)  [0.3]
  --use_attention           Enable Bahdanau attention           [True]
  --no-use_attention        Ablation: use final hidden state
  --attn_dim INT            Attention projection size           [128]
  --num_classes INT         Output classes                      [2]

Training
  --batch_size INT          Mini-batch size                     [32]
  --learning_rate FLOAT     Adam initial LR                     [1e-3]
  --weight_decay FLOAT      Adam L2 weight decay                [1e-5]
  --use_class_weights       Inverse-frequency loss weighting    [True]
  --no-use_class_weights
  --epochs INT              Maximum training epochs             [20]
  --device STR              auto | cpu | cuda | mps             [auto]
  --clip_grad FLOAT         Gradient clipping max-norm          [1.0]
  --patience INT            Early-stopping patience (epochs)    [5]
  --lr_patience INT         ReduceLROnPlateau patience          [2]

Checkpointing
  --checkpoint_dir PATH     Directory for saved checkpoints     [checkpoints]
  --resume_from PATH        Resume from a .pt checkpoint        [None]

Visualisation
  --viz_output_dir PATH     Directory for output PNGs           [visualizations]
  --viz_samples INT         Number of attention plots to save   [5]

Weights & Biases
  --use_wandb               Enable W&B tracking                 [True]
  --no-use_wandb
  --wandb_project NAME      W&B project name                    [bilstm-sentiment]
  --wandb_run_name NAME     W&B run name (auto-generated)       [None]
  --wandb_entity NAME       W&B username or team                [None]
```

---

### 6.3 Recommended Runs

#### Baseline — random embeddings

```bash
python train.py \
  --dropout 0.5 \
  --weight_decay 1e-4
```

#### Best single-model — GloVe 200d, frozen

Achieves the best trade-off between validation F1 and overfitting on this dataset.

```bash
python train.py \
  --embedding_type glove \
  --glove_path data/glove.6B.200d.txt \
  --embedding_dim 200 \
  --freeze_embeddings \
  --dropout 0.5 \
  --weight_decay 1e-4
```

#### Ablation — no attention

```bash
python train.py \
  --no-use_attention \
  --embedding_type glove \
  --glove_path data/glove.6B.200d.txt \
  --embedding_dim 200 \
  --freeze_embeddings
```

#### Resume from checkpoint

```bash
python train.py \
  --resume_from checkpoints/epoch_004.pt \
  --embedding_type glove \
  --glove_path data/glove.6B.200d.txt \
  --embedding_dim 200
```

---

## 7. Model Details

### 7.1 Bahdanau Attention

The attention mechanism used is **Bahdanau additive attention** (also called "concat" attention).  Given the sequence of BiLSTM encoder outputs `h = (h₁, …, hT)` and a query vector `s` (the concatenated final forward and backward hidden states of the last LSTM layer), the scoring function is:

```
eⱼ = vᵀ · tanh( W₁ · hⱼ  +  W₂ · s )
αⱼ = softmax(e)ⱼ
ctx = Σⱼ αⱼ · hⱼ
```

where `W₁ ∈ ℝ^{attn_dim × encoder_dim}`, `W₂ ∈ ℝ^{attn_dim × query_dim}`, and `v ∈ ℝ^{attn_dim}` are all learnable parameters, and `attn_dim` (default 128) is the internal projection size.

Padding positions are masked with `-∞` before the softmax so they receive zero weight.  An `nan_to_num` guard handles the degenerate case where an entire sequence is padding.

The context vector `ctx` (shape `(B, 2H)`) is passed through a dropout layer and then the final linear classifier.  The attention weights `α` (shape `(B, T)`) are returned alongside logits and used for visualisation.

**Why Bahdanau over dot-product attention?**  Dot-product (Luong) attention scales the query and key vectors directly; Bahdanau uses a separate learned projection, which makes it better suited to cases where the query and encoder dimensions differ.  For a classification task where the "query" is the full-sequence summary state, Bahdanau tends to produce more focused attention distributions.

### 7.2 Class-Weighted Loss

With a ~1:3.5 class ratio, a plain cross-entropy loss drives the model towards predicting Positive almost always (high accuracy, poor Negative recall).  Inverse-frequency weighting corrects this:

```
wₙₑg = N / (num_classes × count_neg)   ≈ 2.24
wₚₒₛ = N / (num_classes × count_pos)   ≈ 0.64
```

The weights are computed from the full dataset before splitting (stratified splits preserve the ratio) and passed to `nn.CrossEntropyLoss(weight=...)`.  Negative examples contribute ~3.5× more to the loss than Positive examples, forcing the model to learn a boundary that handles both classes well.

Class weighting is on by default and can be disabled with `--no-use_class_weights`.

### 7.3 Regularisation Strategy

The model is prone to overfitting on an 18 k sample dataset (the training loss can reach 0.09 while the validation loss rises above 1.0 within 12 epochs without regularisation).  The following measures are applied:

| Technique | Where | Default |
|---|---|---|
| Dropout | After embedding, between LSTM layers, before classifier | 0.3 (recommend 0.5) |
| L2 weight decay | Adam optimiser | 1e-5 (recommend 1e-4) |
| Gradient clipping | After backward pass | max-norm 1.0 |
| Frozen embeddings | GloVe path — removes ~1.4 M trainable params | False (recommend True with GloVe) |
| Early stopping | Monitor val macro-F1, patience 5 | on |
| ReduceLROnPlateau | Halve LR when val-F1 plateaus, patience 2 | on |

---

## 8. Experiment Tracking — Weights & Biases

Every training run logs the following to a **locally-hosted W&B server** (no cloud account needed):

| What is logged | When |
|---|---|
| All hyper-parameters from `Config` | `wandb.init()` at run start |
| `train/loss`, `train/acc`, `train/f1` | End of every epoch |
| `val/loss`, `val/acc`, `val/f1` | End of every epoch |
| `lr` (current learning rate) | End of every epoch |
| `best-model` artifact (best.pt) | Every time val F1 improves |
| Test classification report | After final evaluation |
| Training history plot (PNG) | After training completes |
| Attention visualisation PNGs | After training completes |

W&B run names are auto-generated from key hyper-parameters, e.g. `glove-h128-attn-cw`, making it easy to compare runs in the UI.

### Starting the local W&B server

```bash
# Start the server (first time: create an account at http://localhost:8080)
docker compose up wandb-server

# Copy .env.example and paste your API key
cp .env.example .env
# edit .env → WANDB_API_KEY=<key from http://localhost:8080/settings>
```

### Training with W&B tracking

```bash
# W&B is enabled by default; set WANDB_BASE_URL to point at the local server
WANDB_BASE_URL=http://localhost:8080 python train.py \
  --embedding_type glove \
  --glove_path data/glove.6B.200d.txt \
  --embedding_dim 200
```

Or via Docker Compose (the `WANDB_BASE_URL` is injected automatically from `docker-compose.yml`):

```bash
docker compose run trainer \
  --embedding_type glove \
  --glove_path data/glove.6B.200d.txt \
  --embedding_dim 200 \
  --freeze_embeddings \
  --dropout 0.5
```

Disable W&B entirely:

```bash
python train.py --no-use_wandb ...
```

---

## 9. Inference Server

After training, `checkpoints/best.pt` and `checkpoints/preprocessor.pkl` (the fitted vocabulary) are used to serve predictions through a **FastAPI** application.

### 9.1 Browser UI

Navigate to `http://localhost:8000` after starting the server.  The UI provides:

- A text area where you type the feedback comment
- An **Analyse** button (or `Ctrl+Enter`)
- Predicted label + confidence (%)
- Horizontal probability bars for all classes
- A **token-level attention heatmap** — each token is coloured proportionally to its attention weight (darker = more attended), with exact percentages shown on hover

### 9.2 REST API

Full interactive docs are available at `http://localhost:8000/docs` (Swagger UI).

#### `GET /health`

Liveness probe used by both Docker Compose and Kubernetes.

```json
{"status": "ok", "model_loaded": true}
```

#### `GET /model-info`

Returns the training configuration and best validation F1.

```json
{
  "embedding_type": "glove",
  "hidden_size": 128,
  "num_layers": 2,
  "use_attention": true,
  "num_classes": 2,
  "label_names": ["Negative", "Positive"],
  "best_val_f1": 0.6821,
  "trained_epoch": 6,
  "checkpoint_path": "checkpoints/best.pt"
}
```

#### `POST /predict`

**Request**

```json
{"text": "The professor explained every concept very clearly and the assignments were well-designed."}
```

**Response**

```json
{
  "label": "Positive",
  "label_index": 1,
  "confidence": 0.923,
  "probabilities": {
    "Negative": 0.077,
    "Positive": 0.923
  },
  "attention": [
    {"token": "explained",    "weight": 0.1432},
    {"token": "clearly",      "weight": 0.1187},
    {"token": "well-designed","weight": 0.0984},
    ...
  ]
}
```

#### `POST /predict/batch`

Accepts a JSON array of `{"text": "..."}` objects and returns an array of `PredictResponse` objects.

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '[{"text": "Great course!"},{"text": "Very confusing lectures."}]'
```

#### Start locally (no Docker)

```bash
pip install -e ".[serve]"
uvicorn serve.app:app --host 0.0.0.0 --port 8000
```

---

## 10. Docker

Two separate Dockerfiles keep image sizes appropriate for their purpose:

| Image | Base | PyTorch variant | Approximate size |
|---|---|---|---|
| `Dockerfile` (training) | `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` | CUDA | ~8 GB |
| `Dockerfile.serve` (serving) | `python:3.12-slim` | CPU-only wheel | ~400 MB |

The serving image is intentionally CPU-only.  Single-sentence inference is fast on CPU and avoids the cost and complexity of exposing a GPU to the serving container.

### 10.1 Training Container

Build and run the trainer in isolation:

```bash
docker build -t bilstm-trainer .

docker run --gpus all \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/checkpoints:/app/checkpoints \
  -v $(pwd)/visualizations:/app/visualizations \
  -v $(pwd)/embeddings:/app/embeddings \
  bilstm-trainer \
  --embedding_type glove \
  --glove_path data/glove.6B.200d.txt \
  --embedding_dim 200 \
  --freeze_embeddings \
  --dropout 0.5
```

### 10.2 Serving Container

Build and run the server in isolation:

```bash
docker build -f Dockerfile.serve -t bilstm-serve .

docker run -p 8000:8000 \
  -v $(pwd)/checkpoints:/app/checkpoints:ro \
  bilstm-serve
```

Open `http://localhost:8000`.

### 10.3 Full Stack with Docker Compose

The `docker-compose.yml` defines three services:

| Service | Image | Purpose | URL |
|---|---|---|---|
| `wandb-server` | `wandb/local:latest` | Local W&B experiment tracker | `http://localhost:8080` |
| `trainer` | built from `Dockerfile` | GPU training + W&B logging | — |
| `serve` | built from `Dockerfile.serve` | FastAPI inference server | `http://localhost:8000` |

#### First-time W&B setup

```bash
# 1. Start the W&B server
docker compose up wandb-server

# 2. Open http://localhost:8080 → create an account → copy your API key
# 3. Paste the key into .env
cp .env.example .env
# WANDB_API_KEY=<your-key>
```

#### Training run

```bash
docker compose run trainer \
  --embedding_type glove \
  --glove_path data/glove.6B.200d.txt \
  --embedding_dim 200 \
  --freeze_embeddings \
  --dropout 0.5 \
  --weight_decay 1e-4
```

#### Start inference server

```bash
# Training must have completed first (produces best.pt + preprocessor.pkl)
docker compose up serve
```

#### Start everything

```bash
docker compose up
```

---

## 11. Kubernetes — kubeadm Bare-Metal

The manifests in `k8s/` target a two-node kubeadm cluster: one control node and one compute node (this machine, named **CN01**).

### Architecture

```
  ┌─────────────────────────┐          ┌──────────────────────────────┐
  │  Control node           │          │  Compute node (CN01)         │
  │  API server / scheduler │          │  GPU + checkpoint files      │
  │                         │  ──────▶ │                              │
  │                         │          │  Pod: bilstm-serve (×2)      │
  │                         │          │  NodePort: 30800             │
  └─────────────────────────┘          └──────────────────────────────┘
```

All serving pods are pinned to the compute node via `nodeSelector: kubernetes.io/hostname: CN01` because that is where the `local` PersistentVolume lives (on-disk checkpoint files).  The `ReadOnlyMany` PV allows multiple replicas to mount the same files simultaneously.

### Manifest overview

| File | Resource | Purpose |
|---|---|---|
| `k8s/pv-kubeadm.yaml` | `PersistentVolume` | `local` volume at `/opt/bilstm-checkpoints` on CN01, bound by node affinity |
| `k8s/deployment.yaml` | `Deployment` + `PVC` | 2 replicas, nodeSelector, liveness/readiness probes, resource limits |
| `k8s/service.yaml` | `Service` | `NodePort:30800` — accessible at `http://<ANY_NODE_IP>:30800` |

### Deployment walkthrough

#### 1. Copy checkpoint files onto CN01

```bash
sudo mkdir -p /opt/bilstm-checkpoints
sudo cp checkpoints/best.pt checkpoints/preprocessor.pkl /opt/bilstm-checkpoints/
sudo chmod -R 755 /opt/bilstm-checkpoints
```

#### 2. Build the serving image and load it into containerd

```bash
docker build -f Dockerfile.serve -t bilstm-serve:latest .
docker save bilstm-serve:latest | sudo ctr -n k8s.io images import -
```

> If your cluster uses `crio` instead of `containerd`: `docker save bilstm-serve:latest | sudo podman load`

#### 3. Apply manifests

```bash
kubectl apply -f k8s/pv-kubeadm.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

#### 4. Verify

```bash
kubectl get pods -l app=bilstm-serve
kubectl get svc bilstm-serve

# Should show two Running pods and NodePort 80:30800/TCP
```

#### 5. Access the API

```bash
# From anywhere on the same network
curl http://<CN01_IP>:30800/health

# Browser UI
open http://<CN01_IP>:30800
```

#### Rolling update after retraining

```bash
# Copy new checkpoint files
sudo cp checkpoints/best.pt checkpoints/preprocessor.pkl /opt/bilstm-checkpoints/

# Rebuild and reload the image, then restart pods to pick up the new weights
docker build -f Dockerfile.serve -t bilstm-serve:latest .
docker save bilstm-serve:latest | sudo ctr -n k8s.io images import -
kubectl rollout restart deployment/bilstm-serve
kubectl rollout status  deployment/bilstm-serve
```

---

## 12. Configuration Reference

All parameters are defined in `bilstm_attention/config.py` as a `Config` dataclass.  Every field has a corresponding `--flag` in the CLI.

### Data

| Parameter | Default | Description |
|---|---|---|
| `url` | Mendeley URL | Dataset download URL |
| `data_path` | `data/data.csv` | Local CSV path |
| `text_col` | `comments` | Column name for text |
| `label_col` | `star_rating` | Column name for label |
| `label_names` | `["Negative","Positive"]` | Display names |
| `max_seq_len` | `256` | Token truncation length |
| `test_size` | `0.2` | Test split fraction |
| `val_size` | `0.1` | Validation split fraction |
| `seed` | `42` | Random seed |

### Embedding

| Parameter | Default | Description |
|---|---|---|
| `embedding_type` | `random` | `random` / `glove` / `llm` |
| `embedding_dim` | `100` | Embedding dimensions |
| `glove_path` | `None` | Path to GloVe `.txt` (auto-download if None) |
| `llm_model` | `bert-base-uncased` | HuggingFace model ID |
| `llm_layer` | `-1` | Transformer layer to extract |
| `freeze_embeddings` | `False` | Freeze weights after init |

### Model

| Parameter | Default | Description |
|---|---|---|
| `hidden_size` | `128` | LSTM units per direction |
| `num_layers` | `2` | Stacked LSTM layers |
| `dropout` | `0.3` | Dropout probability |
| `use_attention` | `True` | Bahdanau attention on/off |
| `attn_dim` | `128` | Attention projection size |
| `num_classes` | `2` | Output classes |

### Training

| Parameter | Default | Description |
|---|---|---|
| `batch_size` | `32` | Mini-batch size |
| `learning_rate` | `1e-3` | Adam LR |
| `weight_decay` | `1e-5` | Adam L2 regularisation |
| `use_class_weights` | `True` | Inverse-frequency loss weighting |
| `epochs` | `20` | Maximum epochs |
| `device` | `auto` | `auto` picks CUDA > MPS > CPU |
| `clip_grad` | `1.0` | Gradient clipping max-norm |
| `patience` | `5` | Early-stopping patience |
| `lr_patience` | `2` | LR scheduler patience |

### Checkpointing

| Parameter | Default | Description |
|---|---|---|
| `checkpoint_dir` | `checkpoints` | Directory for `.pt` files |
| `resume_from` | `None` | Path to resume from |

### Visualisation

| Parameter | Default | Description |
|---|---|---|
| `viz_output_dir` | `visualizations` | Output PNG directory |
| `viz_samples` | `5` | Samples to visualise (from test set) |

### Weights & Biases

| Parameter | Default | Description |
|---|---|---|
| `use_wandb` | `True` | Enable tracking |
| `wandb_project` | `bilstm-sentiment` | Project name |
| `wandb_run_name` | `None` | Auto-generated if None |
| `wandb_entity` | `None` | Username or team |

---

## 13. Visualisations

Training produces the following outputs in [`visualizations/`](visualizations/):

### Training history

[`visualizations/training_history.png`](visualizations/training_history.png)

![Training history](visualizations/training_history.png)

Two side-by-side plots showing **Cross-Entropy Loss** and **Macro F1** across epochs for both the train and validation splits.  Useful for diagnosing overfitting (diverging train/val loss) or underfitting (both curves plateauing at a high loss).

### Attention visualisations

One image per test-set sample, saved to `visualizations/sample_XX.png`.  Each image contains three panels:

```
┌──────────────────────────────┬──────────────────┐
│  Token Attention Heatmap     │  Attention Word  │
│                              │  Cloud           │
│  Grid of coloured cells,     │  Tokens sized    │
│  one per token.              │  by weight.      │
│  Colour ∝ attention weight   │                  │
├──────────────────────────────┴──────────────────┤
│  Explanation panel                              │
│  • Predicted label + confidence                 │
│  • Correct / Incorrect verdict                  │
│  • Class probability distribution               │
│  • Top-6 most attended tokens                   │
│  • Attention focus metric (entropy-based %)     │
└─────────────────────────────────────────────────┘
```

Attention focus is measured as `(1 − H(α) / log T) × 100 %` where `H(α)` is the Shannon entropy of the attention distribution.  A highly focused attention (≥ 70 %) means the model relies on a few key tokens; a diffuse distribution (< 40 %) means influence is spread across the whole sentence.

| Sample | Preview |
|---|---|
| [sample_00.png](visualizations/sample_00.png) | ![sample 00](visualizations/sample_00.png) |
| [sample_01.png](visualizations/sample_01.png) | ![sample 01](visualizations/sample_01.png) |
| [sample_02.png](visualizations/sample_02.png) | ![sample 02](visualizations/sample_02.png) |
| [sample_03.png](visualizations/sample_03.png) | ![sample 03](visualizations/sample_03.png) |
| [sample_04.png](visualizations/sample_04.png) | ![sample 04](visualizations/sample_04.png) |

---

## 14. Development

### Running tests

```bash
pip install -e ".[dev]"
pytest
```

### Code style

```bash
black .
flake8 bilstm_attention/ serve/ train.py
mypy bilstm_attention/ serve/
```

### Extending the attention mechanism

`BahdanauAttention` inherits from `BaseAttention` (an abstract class in `bilstm_attention/model/attention.py`).  To plug in a different attention implementation (e.g., scaled dot-product), subclass `BaseAttention`, implement `forward(encoder_outputs, query, mask)`, and pass an instance to the `BiLSTMClassifier` constructor via the `attention_module` argument:

```python
from bilstm_attention.model.attention import BaseAttention
import torch, torch.nn.functional as F

class DotProductAttention(BaseAttention):
    def forward(self, encoder_outputs, query, mask=None):
        # query: (B, 2H) → (B, 1, 2H)
        scores = torch.bmm(query.unsqueeze(1), encoder_outputs.transpose(1, 2)).squeeze(1)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        alpha = F.softmax(scores, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        context = torch.bmm(alpha.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, alpha

model = BiLSTMClassifier(..., attention_module=DotProductAttention())
```

### Adding a new embedding mode

1. Add a branch in `train.py`'s `run_standard()` to build a `pretrained_embeddings` tensor.
2. Pass it to `BiLSTMClassifier(pretrained_embeddings=...)`.
3. The rest of the pipeline (training, evaluation, serving) requires no changes.
