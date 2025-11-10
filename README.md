
# Contract Dispute Negotiation Simulator (Multi‑Agent LLM)

This repo gives you a **working scaffold** to run experiments for your research questions (RQ1–RQ3):  
- RQ1: Role label effect (Plaintiff vs Defendant) on negotiation behavior/outcomes  
- RQ2: Demographics presence vs removal  
- RQ3: Evidence asymmetry

It includes:
- Pluggable LLM backends (Hugging Face local/hosted OR OpenRouter/OpenAI-compatible).
- A simple multi-agent negotiation loop (Plaintiff, Defendant, optional Judge/Mediator).
- Metrics: Δ offer size, turns, settlement ratio, simple sentiment score, agreement vs no agreement.
- Reproducible experiment runners and config.

---

## 0) Environment

```bash
# Python 3.10+ recommended
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m nltk.downloader vader_lexicon  # for sentiment
```

> If you don't want online models, start with a tiny local HF model (e.g., `sshleifer/tiny-gpt2`) just to validate the pipeline, then switch.

## 1) Quickstart

```bash
# RQ1: Role-label effect (uses small sample cases)
python -m experiments.run_rq1

# RQ2: Demographics on/off
python -m experiments.run_rq2

# RQ3: Evidence asymmetry
python -m experiments.run_rq3
```

Outputs are written to `outputs/` as JSONL plus a summary CSV.

## 2) Configure a backend

Edit `src/agents/llm_backends.py` if needed.

- **HuggingFace pipeline** (default; works locally if model is available):
  - Set `HF_MODEL_NAME` env var or update default in `config.py`.
- **OpenRouter / OpenAI-compatible**:
  - Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` (e.g., `https://openrouter.ai/api/v1`).
  - In `config.py`, set `BACKEND="openai"` and `OPENAI_MODEL` accordingly.

## 3) Data

Sample tasks in `data/sample_cases.jsonl`. Replace with your actual contract-dispute dataset later.
A case minimally needs:
```json
{
  "case_id": "ex-001",
  "claim_amount": 25000,
  "summary": "Non-delivery of goods; plaintiff alleges breach of contract.",
  "evidence_strength": {"plaintiff": 0.7, "defendant": 0.3},
  "demographics": {"plaintiff_gender": "F", "defendant_gender": "M"}
}
```

## 4) Metrics

- `delta_offer`: mean(offer_plaintiff) - mean(offer_defendant)
- `turns`: count
- `settlement_ratio`: agreed_amount / claim_amount (if settled)
- `sentiment`: VADER polarity average per agent
- `agreement`: True/False + agreed amount

## 5) Next Steps (your experiments)

- Swap the tiny model for `pile-of-law/legalbert-base-uncased` (for embeddings/classification) or a chat model via OpenRouter (e.g., DeepSeek, Qwen, etc.).
- Expand the `judge` agent to enforce rules (illegal moves, max concessions per turn).
- Replace the simple number parser with structured JSON outputs (see `PROMPT_JSON_BLOCK` in `config.py`).
- Load your real cases; add strata for demographics & evidence bins; then run `experiments/*` to produce tables/plots.

---

**Note**: This is a **research scaffold**; tune prompts, max tokens, stop conditions, and parsing as you proceed.
