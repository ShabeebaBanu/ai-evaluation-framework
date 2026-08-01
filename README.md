# Human-Aligned AI Evaluation Framework

AI-powered subjective answer evaluation system for descriptive student answers. The project is organized as a three-module pipeline:

```text
Question + Student Answer + Marking Scheme
        |
        v
Module 1: NLU / Answer Understanding
        |
        v
Module 2: Human-like Scoring + Partial Credit
        |
        v
Module 3: Feedback + Explainability + Fairness
        |
        v
Final Evaluation Report
```

## Current Module 1 Integration

Module 1 now uses the integrated **Cleanstream** pipeline inside the team project structure.

Active Module 1 engine:

```text
src/module1/module1_features.py
```

Team-facing adapter:

```text
src/module1/analyzer.py
```

The adapter lets the Cleanstream pipeline plug into the existing Module 2 and Module 3 inputs without changing the teammates' modules.

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure dataset access
# Edit config/config.yaml with the Google Sheet URL.
# Place service_account.json in config/ if using Google Sheets.

# 4. Train all modules
python training/train_all.py

# 5. Run a sample prediction
python prediction/predict_pipeline.py

# 6. Start API
uvicorn src.api.main:app --reload
```

API docs:

```text
http://localhost:8000/docs
```

## Module 1 Input Flow

During prediction, input enters through:

```text
src/api/main.py
  -> prediction/predict_pipeline.py
  -> prediction/predict_module1.py
  -> src/module1/analyzer.py
  -> src/module1/module1_features.py
```

The main input fields are:

```text
question
student_answer
scheme / marking scheme
evaluation_criteria
difficulty_level
question_id
```

During training, Module 1 is run by:

```text
training/train_module1.py
```

It creates:

```text
data/processed/module1_train_features.json
```

Module 2 reads that JSON file for model training.

## Module 1 Processing Steps

### 1. Preprocessing

File:

```text
src/module1/preprocessing/preprocessing.py
```

Preprocessing performs:

- Unicode normalization
- lowercasing
- newline cleanup
- bracket-noise cleanup such as `[[` and `]]`
- quote normalization
- regex-based symbol cleanup
- whitespace normalization
- simple regex tokenization
- dataframe column normalization to lowercase `snake_case`

It creates cleaned text columns such as:

```text
synthetic_answer_clean
student_answer_clean
question_clean
```

### 2. Marking Scheme / Model Answer Selection

Module 1 selects the reference answer from columns such as:

```text
scheme
model_answer
marking_schema_answer
marking_scheme_answer
rubric_answer
```

In this project, the main column is:

```text
scheme
```

The pipeline intentionally does not treat `generated_answer` as the default marking scheme source.

### 3. Expected Concept Creation

Files:

```text
src/module1/concept_coverage/concept_generation.py
src/module1/concept_coverage/concepts_reference.py
src/module1/concept_coverage/concept_coverage.py
```

Configured by:

```yaml
concept_source: auto
```

Concept source options:

```text
generated     -> use FLAN-T5 generated concepts
reference     -> use data/reference/concepts.csv
keywords      -> use dataset keyword column
model-answer  -> split marking scheme into concept statements
auto          -> generated/reference concepts with model-answer fallback
```

The FLAN-T5 concept generator uses:

```text
google/flan-t5-small
```

Its task is to extract concise grading concepts from the marking scheme. Generated concepts are cached in:

```text
data/reference/generated_concepts.csv
```

### 4. Concept Coverage

Files:

```text
src/module1/concept_coverage/concept_coverage.py
src/module1/concept_coverage/llm_concept_coverage.py
```

Default backend:

```yaml
concept_backend: nli
```

For each expected concept, Module 1 runs Natural Language Inference:

```text
premise    = student answer
hypothesis = expected concept
```

The NLI model returns:

```text
entailment
neutral
contradiction
```

Concept label rules:

```text
covered = entailment >= 0.62 and contradiction < 0.60
partial = entailment >= 0.35 or token_overlap >= 0.35
missing = otherwise
```

Scores:

```text
covered = 1.0
partial = 0.5
missing = 0.0
```

Final coverage:

```text
concept_coverage_ratio = weighted average of concept scores
```

Important outputs:

```text
concepts_present
concepts_partial
concepts_missing
concept_prediction_details
concept_coverage_ratio
concept_backend
concept_source
```

### 5. Semantic Similarity

File:

```text
src/module1/semantic_similarity/semantic_similarity.py
```

Default backend:

```yaml
similarity_backend: sentence-bert
```

Sentence-BERT process:

```text
clean student answer
clean marking scheme
encode both texts with all-MiniLM-L6-v2
normalize embeddings
compute cosine similarity
```

Output:

```text
semantic_similarity_score
```

Fallback backend:

```text
tfidf
```

TF-IDF uses word n-grams `(1, 2)`, English stop-word removal, and cosine similarity. The vectorizer is fit on model-answer text only, so the evaluated student answer does not affect its own scoring vocabulary.

### 6. Reasoning Quality

File:

```text
src/module1/reasoning/reasoning.py
```

Default backend:

```yaml
reasoning_backend: nli
```

First, Module 1 checks whether the question requires reasoning. It uses:

```text
data/reference/question_requirements.csv
```

If no explicit requirement is available, it infers from the question wording:

```text
evaluate / assess / justify       -> critical_evaluation
compare / contrast / distinguish  -> comparative_reasoning
why / how / impact / role         -> causal_explanation
explain / discuss                 -> descriptive_explanation
otherwise                         -> not_required
```

If reasoning is required, Module 1 builds a reasoning hypothesis and checks whether the student answer entails it.

Example hypothesis:

```text
The answer explains why or how the result happens by linking causes, effects, or supporting evidence.
```

Thresholds:

```text
good    = entailment >= 0.62
partial = entailment >= 0.35
poor    = otherwise
```

Scores:

```text
good = 1.0
partial = 0.5
poor = 0.0
```

It also counts explicit reasoning markers:

```text
because
therefore
as a result
which means
this leads to
due to
however
although
thereby
so
```

Important outputs:

```text
reasoning_required
reasoning_expected_type
reasoning_quality
reasoning_quality_score
reasoning_connective_count
reasoning_connective_density
reasoning_backend
```

### 7. Contradiction Detection

File:

```text
src/module1/reasoning/reasoning.py
```

Default backend:

```yaml
contradiction_backend: nli
```

NLI contradiction detection:

```text
premise    = student answer
hypotheses = expected concepts
```

The pipeline finds the expected concept with the highest contradiction score.

Rule:

```text
contradiction_detected = contradiction_score >= 0.60
```

The adapter converts this into team-facing status:

```text
NONE
MINOR
MAJOR
```

Important outputs:

```text
contradiction_detected
contradiction_score
contradiction_status
contradiction_source_concept
contradiction_detail
```

### 8. Language Quality And Noise Detection

File:

```text
src/module1/language_quality/language_quality.py
```

Default backend:

```yaml
language_check_backend: simple
```

The simple backend checks:

- known misspellings
- repeated punctuation
- bracket artifacts

Optional backend:

```text
languagetool
```

Language quality score:

```text
error_rate = language_error_count / word_count
language_quality_score = 1 - min(error_rate * 5, 1)
```

Important outputs:

```text
spelling_error_count
grammar_error_count
language_error_count
language_quality_score
```

The adapter maps these into Module 2 fields:

```text
grammar_score
spelling_score
```

### 9. Cross-Question Relevance

File:

```text
src/module1/module1_features.py
```

This checks whether the answer appears to match a different question better than its own question.

Algorithm:

```text
compare answer with its own model answer
compare answer with every other model answer
if another model answer is better by margin >= 0.05:
    cross_question_flag = True
```

Outputs:

```text
cross_question_flag
best_matching_question_id
best_cross_question_score
actual_question_similarity
```

## Shared NLI Engine

File:

```text
src/module1/nli/nli.py
```

Default model:

```text
MoritzLaurer/deberta-v3-base-mnli-fever-anli
```

The same NLI engine is shared by:

- concept coverage
- reasoning quality
- contradiction detection

It batches premise/hypothesis pairs and returns:

```text
label
entailment score
neutral score
contradiction score
```

## Module 1 Fallback Paths

Fallbacks are preserved from the Cleanstream implementation.

```text
Sentence-BERT similarity -> TF-IDF similarity
generated concepts       -> reference concepts -> model-answer split
NLI concept coverage     -> trained-llm -> weak-score
NLI reasoning            -> rule-based reasoning
NLI contradiction        -> rule-based contradiction
simple language check    -> languagetool or none
```

Weak-score concept fallback:

```text
ai_score >= 4.0 -> covered
ai_score >= 2.0 -> partial
otherwise       -> missing
```

Rule-based reasoning fallback:

```text
0 reasoning markers  -> poor
1-2 markers          -> partial
3+ markers           -> good
```

## Module 1 Output Contract

The Cleanstream pipeline produces many rich internal columns. The adapter in `src/module1/analyzer.py` maps them to the team fields expected by Module 2 and Module 3.

Important fields for Module 2:

```text
semantic_similarity_score
concept_coverage_ratio
reasoning_score
contradiction_score
grammar_score
spelling_score
difficulty_level
token_count
```

Important fields for Module 3:

```text
concepts_present
concepts_missing
reasoning_quality
contradiction_status
semantic_similarity_score
concept_coverage_ratio
```

## Connection To Module 2

Training:

```text
training/train_module1.py
  -> src/module1/analyzer.py analyze_records()
  -> data/processed/module1_train_features.json
  -> training/train_module2.py
```

Runtime:

```text
prediction/predict_pipeline.py
  -> Module 1 output dictionary
  -> prediction/predict_module2.py
  -> src/module2/scorer.py
```

Module 2 uses Module 1 features for:

- weight learning
- difficulty-aware scoring
- quality classification
- partial credit allocation

Examples:

```text
concept_coverage_ratio -> concept marks
reasoning_score        -> reasoning marks
semantic_similarity    -> relevance/completeness
grammar_score          -> organization
contradiction_status   -> penalty
```

## Connection To Module 3

Runtime:

```text
prediction/predict_pipeline.py
  -> Module 1 output dictionary
  -> Module 2 output dictionary
  -> prediction/predict_module3.py
  -> src/module3/explainer.py
```

Module 3 does not run a second Module 1 pipeline. It reads the output from Module 1 and uses it for:

- feedback generation
- missing concept ranking
- reasoning quality explanation
- contradiction explanation
- fairness checks
- consistency checks

## Module 1 Web Demo

Run:

```bash
python scripts/run_module1_demo_server.py
```

Then open:

```text
http://127.0.0.1:8765
```

The demo supports:

```text
NLI path
Trained model path
Lightweight fallback path
```

It displays:

- concept coverage
- semantic similarity
- reasoning quality
- contradiction status
- language quality
- concept-level NLI details
- raw Module 1 output row

## Team Responsibilities

| Member | Module | Responsibility |
| --- | --- | --- |
| Member 1 | Module 1 | NLU, concept coverage, reasoning, contradiction detection |
| Member 2 | Module 2 | Human-like scoring, difficulty adjustment, partial credit |
| Member 3 | Module 3 | Feedback, consistency, fairness, API |

## Documentation

See:

```text
docs/IMPLEMENTATION_GUIDE.md
```

for the broader project setup and workflow notes.
