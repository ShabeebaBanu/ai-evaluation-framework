# Human-Aligned AI Evaluation Framework

> **Final Year Research Project** — AI-powered subjective answer evaluation system that evaluates descriptive answers like a human examiner.

## Quick Start

```bash
# 1. Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Configure
# → Edit config/config.yaml with your Google Sheet URL
# → Place service_account.json in config/

# 3. Train
python training/train_all.py

# 4. Predict
python prediction/predict_pipeline.py

# 5. Serve API
uvicorn src.api.main:app --reload
# → Visit http://localhost:8000/docs
```

## Architecture

```
Student Answer + Question + Scheme
           ↓
    ┌── Module 1 ──────────────────────────────┐
    │  Semantic Similarity (Sentence-BERT)     │
    │  Concept Coverage (Generated/NLI)        │
    │  Reasoning Quality (Question-aware NLI)  │
    │  Contradiction Detection (DeBERTa NLI)   │
    │  Language Quality + Relevance Flags      │
    └──────────────────────────────────────────┘
           ↓ NLU Features
    ┌── Module 2 ──────────────────────────────┐
    │  Weight Learning (XGBoost)               │
    │  Difficulty-Aware Scoring (XGBoost)      │
    │  Quality Classification (XGBoost)        │
    │  Partial Credit Allocation (Rule-based)  │
    └──────────────────────────────────────────┘
           ↓ Scores + Marks
    ┌── Module 3 ──────────────────────────────┐
    │  Feedback Generation (FLAN-T5-Small)     │
    │  Consistency Engine (SBERT + Cosine)     │
    │  Fairness Verification (Rule-based)      │
    └──────────────────────────────────────────┘
           ↓
    Final Evaluation Report
```

## Team
| Member | Module | Responsibility |
|--------|--------|----------------|
| Member 1 | Module 1 | NLU & Reasoning Analysis |
| Member 2 | Module 2 | Human-Like Scoring |
| Member 3 | Module 3 | Feedback & Explainability + API |

## Documentation
See [`docs/IMPLEMENTATION_GUIDE.md`](docs/IMPLEMENTATION_GUIDE.md) for full setup and usage instructions.
