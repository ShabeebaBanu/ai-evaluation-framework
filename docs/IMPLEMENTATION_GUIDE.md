# Human-Aligned AI Evaluation Framework
## Complete Implementation & Deployment Guide

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Folder Structure](#2-folder-structure)
3. [Team Module Assignments](#3-team-module-assignments)
4. [Environment Setup](#4-environment-setup)
5. [Google Sheets Setup](#5-google-sheets-setup)
6. [Configuration](#6-configuration)
7. [Training Workflow](#7-training-workflow)
8. [Testing Workflow](#8-testing-workflow)
9. [Prediction Workflow](#9-prediction-workflow)
10. [FastAPI Setup & Usage](#10-fastapi-setup--usage)
11. [Deployment Guide](#11-deployment-guide)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Project Overview

**Title:** Human-Aligned Artificial Intelligence Framework for Reasoning-Based Evaluation of Descriptive Subjective Answers

This system evaluates long-form, descriptive student answers using a 3-module pipeline:

| Module | Purpose | Team Member |
|--------|---------|-------------|
| Module 1 | NLU & Reasoning Analysis | Member 1 |
| Module 2 | Human-Like Scoring & Partial Credit | Member 2 |
| Module 3 | Feedback, Consistency & Fairness | Member 3 |

### Key Design Decisions
- **No keyword matching** — uses semantic similarity (SBERT) and NLP reasoning analysis
- **Human score priority** — uses `human_score` as target; falls back to `ai_score`
- **Training data** — uses `synthetic_answer` column only (not `generated_answer`)
- **Score scaling** — model predicts 0–5; scaled to `total_marks` using `(score/5) * total_marks`

---

## 2. Folder Structure

```
ai_eval_framework/
├── config/
│   ├── config.yaml              # Main configuration file
│   └── service_account.json     # Google Sheets credentials (you create this)
├── data/
│   ├── raw/                     # Raw data cache (optional)
│   └── processed/
│       └── module1_train_features.json   # Generated after Module 1 training
├── models/
│   ├── module1/                 # No persisted models (uses pre-trained HuggingFace)
│   ├── module2/
│   │   ├── weight_learning_model.joblib
│   │   ├── difficulty_scoring_model.joblib
│   │   └── quality_classifier.joblib
│   └── module3/
│       └── answer_history.json  # Consistency store
├── outputs/
│   └── reports/
│       ├── batch_predictions.json
│       └── model_evaluation.json
├── logs/
│   └── app.log
├── src/
│   ├── utils/
│   │   ├── config_loader.py
│   │   ├── data_loader.py
│   │   └── model_utils.py
│   ├── module1/
│   │   ├── preprocessor.py
│   │   ├── grammar_checker.py
│   │   ├── semantic_similarity.py
│   │   ├── concept_coverage.py
│   │   ├── reasoning_detector.py
│   │   ├── contradiction_detector.py
│   │   └── analyzer.py
│   ├── module2/
│   │   ├── weight_learning.py
│   │   ├── difficulty_scoring.py
│   │   ├── quality_classifier.py
│   │   ├── partial_credit.py
│   │   └── scorer.py
│   ├── module3/
│   │   ├── feedback_generator.py
│   │   ├── consistency_engine.py
│   │   ├── fairness_verifier.py
│   │   └── explainer.py
│   └── api/
│       ├── main.py
│       └── schemas.py
├── training/
│   ├── train_module1.py
│   ├── train_module2.py
│   ├── train_module3.py
│   └── train_all.py
├── prediction/
│   ├── predict_module1.py
│   ├── predict_module2.py
│   ├── predict_module3.py
│   └── predict_pipeline.py
├── tests/
│   ├── unit/
│   │   ├── test_module1.py
│   │   ├── test_module2.py
│   │   └── test_module3.py
│   ├── integration/
│   │   └── test_integration.py
│   ├── api/
│   │   └── test_api.py
│   └── test_model_evaluation.py
├── docs/
│   └── IMPLEMENTATION_GUIDE.md  (this file)
├── requirements.txt
└── pytest.ini
```

---

## 3. Team Module Assignments

### Member 1 — Module 1: NLU & Reasoning Analysis
**Files to own:**
- `src/module1/` (all files)
- `training/train_module1.py`
- `prediction/predict_module1.py`
- `tests/unit/test_module1.py`

**Key responsibilities:**
- Cleanstream text preprocessing and feature extraction
- Semantic similarity using Sentence-BERT, with TF-IDF fallback
- Concept generation/reference loading and NLI concept coverage
- Question-aware reasoning quality detection
- Contradiction detection with DeBERTa-style NLI
- Language quality and cross-question relevance checks

**Current integration note:** `src/module1/analyzer.py` is the team-facing adapter. It calls the Cleanstream `build_module1_features` pipeline and maps its richer feature columns into the Module 2/3 input fields.

---

### Member 2 — Module 2: Human-Like Scoring
**Files to own:**
- `src/module2/` (all files)
- `training/train_module2.py`
- `prediction/predict_module2.py`
- `tests/unit/test_module2.py`

**Key responsibilities:**
- Weight Learning Model (XGBoost regressor)
- Difficulty-Aware Scoring (XGBoost/LightGBM)
- Quality Classifier (XGBoost classifier)
- Partial Credit Allocation Engine (rule-based)

---

### Member 3 — Module 3: Feedback & Explainability
**Files to own:**
- `src/module3/` (all files)
- `training/train_module3.py`
- `prediction/predict_module3.py`
- `tests/unit/test_module3.py`
- `src/api/` (FastAPI)

**Key responsibilities:**
- FLAN-T5 feedback generation
- Consistency engine (embedding-based history comparison)
- Fairness rule verification
- FastAPI integration

---

## 4. Environment Setup

### Prerequisites
- Python 3.10 or 3.11
- pip
- Git

### Step-by-Step

```bash
# 1. Clone your repo and navigate to the project
cd ai_eval_framework

# 2. Create a virtual environment
python -m venv venv

# Activate (Linux/macOS)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download LanguageTool (auto-downloads on first use, ~200MB)
python -c "import language_tool_python; language_tool_python.LanguageTool('en-US')"
```

### HuggingFace Models (auto-downloaded on first use)
- `all-MiniLM-L6-v2` (~90MB) — Sentence-BERT for semantic similarity
- `cross-encoder/nli-deberta-v3-small` (~180MB) — NLI for contradiction detection
- `google/flan-t5-small` (~300MB) — Feedback generation

These download automatically to `~/.cache/huggingface/` on first use.

---

## 5. Google Sheets Setup

### 5.1 Create a Google Cloud Service Account

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project (or use existing)
3. Enable **Google Sheets API** and **Google Drive API**
4. Go to **IAM & Admin → Service Accounts**
5. Create a service account → Download JSON key
6. Save the JSON key as: `config/service_account.json`

### 5.2 Share your Google Sheet

- Open your Google Sheet
- Click **Share**
- Add the service account email (found in the JSON file, field `client_email`)
- Give it **Viewer** access

### 5.3 Configure the Sheet URL

Open `config/config.yaml` and replace:
```yaml
dataset:
  google_sheet_url: "REPLACE_LATER"
```
with your actual Google Sheet URL:
```yaml
dataset:
  google_sheet_url: "https://docs.google.com/spreadsheets/d/YOUR_SHEET_ID/edit#gid=0"
```

### 5.4 Dataset Column Requirements

Your sheet must have columns matching `config.yaml` column names:

| Column | Description |
|--------|-------------|
| `id` | Unique row ID |
| `question_id` | Question identifier |
| `chapter` | Chapter/topic |
| `question` | The exam question |
| `synthetic_answer` | Training answer (**used for training**) |
| `generated_answer` | Reference only (not for training) |
| `difficulty_level` | LOW / MEDIUM / HIGH |
| `answer_quality` | NO_RESPONSE / VERY_LIMITED / BASIC / GOOD / EXCELLENT |
| `keywords` | Comma-separated key concepts |
| `scheme` | Model answer / marking scheme |
| `evaluation_criteria` | JSON weights string |
| `ai_score` | AI-generated score (0–5) |
| `human_score` | Human examiner score (0–5, primary target) |
| `purpose` | train / test / predict |

---

## 6. Configuration

Edit `config/config.yaml` to customise:

```yaml
models:
  module2:
    weight_model: "xgboost"     # Change to "random_forest" if preferred
    difficulty_model: "lightgbm" # Change to "xgboost" if LightGBM not installed
    quality_model: "xgboost"

  module3:
    consistency_threshold: 0.85  # Lower = more strict consistency checking
```

---

## 7. Training Workflow

### Full Training (recommended)
```bash
python training/train_all.py
```

This runs:
1. `train_module1.py` → Extracts NLU features from all training rows → saves to `data/processed/module1_train_features.json`
2. `train_module2.py` → Trains 3 ML models → saves to `models/module2/`
3. `train_module3.py` → Pre-loads FLAN-T5, seeds answer history → saves to `models/module3/answer_history.json`

### Individual Module Training
```bash
python training/train_module1.py  # Feature extraction only
python training/train_module2.py  # ML model training (requires module1 features)
python training/train_module3.py  # History seeding
```

### Expected Duration (first run)
| Step | Duration |
|------|----------|
| Module 1 (50 rows) | ~5–15 min (NLI model is slow) |
| Module 2 | < 1 min |
| Module 3 | ~2 min (model preload) |

> **Tip:** On first run, HuggingFace models will download. Ensure a stable internet connection.

---

## 8. Testing Workflow

### Run unit tests only (no models required)
```bash
pytest -m "not integration and not api" -v
```

### Run API tests (models required)
```bash
pytest tests/api/ -v
```

### Run integration tests (models + Google Sheets required)
```bash
pytest -m integration -v
```

### Run model evaluation on test split
```bash
python tests/test_model_evaluation.py
```
This prints MAE, R², and quality classification report. Results saved to `outputs/reports/model_evaluation.json`.

---

## 9. Prediction Workflow

### Single Answer Prediction
```bash
python prediction/predict_pipeline.py
```
This runs a demo prediction with a hardcoded sample answer.

### Batch Prediction (from Google Sheet predict rows)
```bash
python prediction/predict_pipeline.py --batch
```
All rows with `purpose=predict` are evaluated. Results saved to `outputs/reports/batch_predictions.json`.

### Programmatic Use
```python
from prediction.predict_pipeline import evaluate_single

report = evaluate_single(
    question="Explain Newton's second law.",
    student_answer="Force equals mass times acceleration...",
    scheme="F=ma. Net force causes acceleration...",
    evaluation_criteria_raw='{"total_marks": 10}',
    difficulty_level="MEDIUM",
    question_id="Q001",
)
print(report["final_score"])     # e.g. "7.2 / 10"
print(report["feedback"])        # Examiner feedback
print(report["fairness_status"]) # PASS / WARNING / FAIL
```

---

## 10. FastAPI Setup & Usage

### Start the API server
```bash
# From project root
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/model-status` | Check which models are loaded |
| POST | `/evaluate` | Evaluate a student answer |
| POST | `/train` | Trigger re-training in background |

### Interactive Docs
Visit: `http://localhost:8000/docs`

### Example Request
```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Explain photosynthesis.",
    "student_answer": "Plants use sunlight to make glucose from CO2 and water, producing oxygen.",
    "scheme": "Photosynthesis: chloroplasts, light reactions, Calvin cycle, glucose, O2 byproduct.",
    "evaluation_criteria": "{\"total_marks\": 10}",
    "difficulty_level": "MEDIUM",
    "question_id": "Q1"
  }'
```

### Example Response
```json
{
  "final_score": "7.4 / 10",
  "predicted_quality": "GOOD",
  "quality_confidence": 0.81,
  "feedback": "Your answer demonstrates a good understanding of the basic photosynthesis process...",
  "missing_concepts": ["light-dependent reactions", "Calvin cycle"],
  "consistency_status": "PASS",
  "fairness_status": "PASS",
  "explainability_summary": { ... }
}
```

---

## 11. Deployment Guide

### Option A: Run Locally (Development)
```bash
uvicorn src.api.main:app --reload
```

### Option B: Docker Deployment

Create `Dockerfile`:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -m spacy download en_core_web_sm
COPY . .
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t ai-eval-framework .
docker run -p 8000:8000 -v $(pwd)/config:/app/config ai-eval-framework
```

### Option C: Deploy on a Cloud VM (e.g. Google Cloud Run, AWS EC2)
1. SSH into your VM
2. Clone the repo
3. Follow Environment Setup steps
4. Run with: `uvicorn src.api.main:app --host 0.0.0.0 --port 8000`
5. Use `screen` or `pm2` or a `systemd` service to keep it running

### Production Recommendations
- Add API key authentication (FastAPI `Security` dependency)
- Use `gunicorn` with `uvicorn` workers for multi-process serving
- Set `reload: false` in `config.yaml` for production
- Back up the `models/` directory after training

---

## 12. Troubleshooting

| Problem | Solution |
|---------|----------|
| `spacy model not found` | Run `python -m spacy download en_core_web_sm` |
| `FileNotFoundError: service_account.json` | Place your Google credentials at `config/service_account.json` |
| `FileNotFoundError: weight_learning_model.joblib` | Run `python training/train_all.py` first |
| `gspread.exceptions.SpreadsheetNotFound` | Check the sheet URL in `config.yaml` and ensure the service account has access |
| Module 1 is slow on first run | NLI and SBERT models are downloading from HuggingFace (~500MB total) |
| Low R² on model evaluation | Dataset may be too small; add more training samples with `purpose=train` |
| `OOM error` during NLI | Reduce batch size or use CPU — NLI runs sentence pairs, limit answers to 8 sentences |
| API returns 503 | Models not trained. Call `POST /train` first |
