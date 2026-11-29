# M3: Transformers & Decoding Parameters

Modular PyTorch implementations for **LLM Decoding Parameters**, **Transformer Encoder**, and **Causal Decoder-only Transformer (GPT-style)** from scratch.

## Why This Project Exists & What You Learn

| Module | Why It Is Done | What You Learn |
|---|---|---|
| **1. Decoding Parameters** (`decoding`) | Understand how LLMs turn raw logits into creative vs. deterministic text at inference time. | How **Temperature** sharpens/flattens softmax distributions, how **Top-k** truncates the tail, and how **Top-p (nucleus)** dynamically adapts the candidate pool size. |
| **2. Transformer Encoder** (`transformer_encoder`) | See how bidirectional self-attention understands full-sentence context. | Scaled dot-product `MultiHeadAttention` ($\frac{QK^T}{\sqrt{d_k}}$), sinusoidal `PositionalEncoding`, padding masks, and `[CLS]`-token classification on GLUE SST-2. |
| **3. Causal Decoder** (`transformer_decoder`) | Understand the core architecture behind GPT-style autoregressive LLMs. | Lower-triangular `causal_mask` preventing future-token leakage, shifted next-token cross-entropy training, and autoregressive `generate()` decoding. |

## Project Structure

```text
m3-transformers-and-parameters/
├── configs/                  # YAML experiment configs
├── notebooks/                # Cleaned reference notebooks
├── scripts/                  # CLI entrypoints
├── src/m3_genai/
│   ├── decoding/             # Temperature, top-k, top-p sampling + Groq client
│   ├── transformer_encoder/  # MultiHeadAttention, PositionalEncoding, TransformerEncoder
│   ├── transformer_decoder/  # CausalSelfAttention, TransformerDecoder + generate()
│   └── utils/                # Config loader, CUDA/MPS/CPU device selection, seeding
└── tests/                    # Unit tests for sampling, encoder, and decoder
```

## Setup & Usage

```bash
uv sync

# 1. Decoding & sampling parameter experiments
uv run python scripts/run_decoding_params.py --config configs/model_parameters.yaml

# 2. Transformer Encoder (GLUE SST-2 sentiment classification)
uv run python scripts/run_encoder.py --config configs/transformer_encoder.yaml

# 3. Causal Transformer Decoder (next-token prediction & generation)
uv run python scripts/run_decoder.py --config configs/transformer_decoder.yaml

# Lint & tests
make lint
make test
```

## Observed Local Outputs & How to Read Them

### 1. Decoding & Sampling (`scripts/run_decoding_params.py`)
- `Temperature=0.1` → top-3 probs `[0.9997, 0.0003, 0.0]`
- `Temperature=0.6` → top-3 probs `[0.7089, 0.1869, 0.0687]`
- `Temperature=1.0` → top-3 probs `[0.5037, 0.2263, 0.1242]`
- `Temperature=1.2` → top-3 probs `[0.4365, 0.2241, 0.1359]`
- `Top-k` (`2, 4, 6, 8`) → active tokens `2, 4, 6, 8`
- `Top-p` (`0.5, 0.7, 0.8, 0.85`) → nucleus size `1, 2, 3, 3`
- Plot saved to `artifacts/decoding/temperature_comparison.png`.
- **How to read this**: At `T=0.1`, the top token gets `99.97%` probability (nearly greedy/deterministic, ideal for factual QA). As `T` rises above `1.0`, probability mass spreads across lower-ranked tokens (more diverse/creative, higher hallucination risk). `Top-p` adapts the candidate count (`1` to `3`) based on confidence, unlike fixed `Top-k`.

### 2. Encoder & Decoder Verification
- Unit tests (`tests/test_encoder.py`, `tests/test_decoder.py`) verify attention masking, `[CLS]` classification shapes `(batch, 2)`, causal logit shapes `(batch, seq_len, vocab_size)`, and autoregressive `generate()` output length.

## Datasets, Sources & Licences

| Dataset | Source & Stable Link | Licence | What Is Used |
|---|---|---|---|
| **GLUE SST-2** | [Hugging Face `nyu-mll/glue` (`sst2`)](https://huggingface.co/datasets/nyu-mll/glue) (Socher et al., 2013) | CC0 / Stanford Sentiment Treebank academic terms | `train` and `validation` splits tokenized with `distilbert-base-cased` (Encoder uses `sentence` + `label`; Decoder uses `sentence` only for causal LM). |
