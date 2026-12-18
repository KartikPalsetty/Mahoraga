# Mahoraga — Adaptive Meta-Learning & Model Optimization Framework

> An intelligent self-adaptive AI improvement engine that monitors training behaviour, diagnoses weaknesses, and applies targeted interventions across multiple AI domains — without claiming to be magic.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.x-green)
![Domains](https://img.shields.io/badge/Domains-ML%20%7C%20DL%20%7C%20NLP%20%7C%20RL-blueviolet)
![License](https://img.shields.io/badge/License-MIT-brightgreen)
[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-yellow)](https://colab.research.google.com/github/KartikPalsetty/Mahoraga/blob/main/Mahoraga_Framework-2.ipynb)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.png">
  <img alt="Mahoraga architecture: inputs and optional tuning feed the Mahoraga orchestrator, which loops PerformanceEvaluator, DiagnosticEngine and StrategyEngine over a Sklearn or PyTorch ModelAdapter; NLP, RL and drift modules sit alongside, and results flow to PDF, W&B and FastAPI outputs" src="assets/architecture-light.png" width="100%">
</picture>

---

## What Is Mahoraga

Mahoraga is a modular, extensible research framework that wraps a machine learning or deep learning model and tries to make it better through structured diagnosis and intervention. It acts like an **AI coach for another AI model** — observing how a model trains, identifying what is going wrong, and applying targeted fixes automatically.

It does not guarantee improvements on every pipeline. It is an adaptive experimental framework designed to give you a systematic way to diagnose and act on model weaknesses rather than retraining blindly.

### Domains Covered

| Domain | Support | Key classes |
|--------|---------|-------------|
| Tabular ML | Sklearn classifiers and regressors | `SklearnAdapter` |
| Deep Learning | PyTorch MLP, 1D CNN, any custom `nn.Module` | `PyTorchAdapter`, `PyTorchMLP`, `PyTorchCNN` |
| NLP | HuggingFace Transformers (DistilBERT, BERT, etc.) | `NLPTransformerAdapter` |
| Reinforcement Learning | Stable-Baselines3 (PPO, A2C, DQN) on Gymnasium | `RLAdapter`, `RLMonitor` |
| Drift Detection | KS-test, MMD, PSI | `DriftDetector` |
| Hyperparameter Tuning | Random search, Grid search, Bayesian (Optuna TPE) | `TuningEngine`, `BayesianTuningEngine` |
| Reporting & Serving | PDF report, W&B logging, REST API | `MahoragaPDFReport`, `WandBReporter`, `build_fastapi_app` |

---

## Architecture

Mahoraga is built around five coordinated subsystems controlled by a central orchestrator, `Mahoraga`. Its `run()` method repeats one loop until the model is good enough, stops improving, or runs out of iterations:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/optimization-loop-dark.png">
  <img alt="Mahoraga.run loop: optional random search, fit, evaluate train and validation, diagnose, keep the best adapter, then either stop and analyse errors or apply the top recommendation and iterate" src="assets/optimization-loop-light.png" width="520">
</picture>

The loop stops when any of three conditions holds: `early_stopping_patience` iterations pass without a new best validation score, `DiagnosticEngine` marks the model production-ready (validation score ≥ 0.85 with no open issues), or `max_iterations` is reached. The best adapter seen so far is cloned on every improvement, and the final summary is built from it.

### Five Core Subsystems

**1. ModelAdapter** — Abstract interface (`fit`, `predict`, `predict_proba`, `get_params`, `set_params`, `clone`) implemented by:
- `SklearnAdapter` — wraps any scikit-learn estimator and records train / validation scores per fit
- `PyTorchAdapter` — full training loop with gradient clipping (max norm 5.0), cosine LR scheduling, per-epoch grad-norm tracking and a class-balanced `BCEWithLogitsLoss` for binary tasks
- Model builders: `PyTorchMLP` (Linear → BatchNorm → ReLU → Dropout blocks) and `PyTorchCNN` (two Conv1d blocks + classifier head)

**2. PerformanceEvaluator** — Auto-selects metrics by task type:
- Binary classification: Accuracy, Precision, Recall, F1, MCC, ROC-AUC, Log-loss; ECE via `calibration_check()`
- Multiclass: Accuracy, F1-macro, F1-weighted, MCC, ROC-AUC (OvR), Log-loss
- Regression: RMSE, MAE, R²
- Primary score used by the loop: F1 (binary), F1-weighted (multiclass), R² (regression)

**3. DiagnosticEngine** — Detects:
- Overfitting, underfitting and suspicious train underperformance from the train–validation gap
- Stagnant learning (flat validation scores across fits)
- Vanishing / exploding gradients from `PyTorchAdapter` grad norms
- Class imbalance effects (per-class recall below 0.4)
- High-confidence misclassifications via `analyze_errors()`
- A quick per-feature mean-shift score via `detect_drift()` (the full KS / MMD / PSI suite lives in `DriftDetector`)

**4. StrategyEngine** — Maps detected issues to ranked interventions and applies them:
- Regularization tuning, model-complexity reduction, weight decay scaling
- Learning rate reduction, longer training, optimizer switching
- Class weight balancing, plus domain-specific architecture advice (`tabular`, `cnn`, `nlp`, `rl`)

**5. TuningEngine** — Search before or alongside the loop:
- Random search with adaptive space narrowing (`adaptive_narrow()`)
- Grid search
- Bayesian optimization in `BayesianTuningEngine` — Optuna TPE sampler (seeded) with a MedianPruner, plus `importance_report()` for hyperparameter importance

### Domain Modules

- **`NLPTransformerAdapter`** — HuggingFace sequence classification with AdamW, linear warmup (10% of steps), gradient clipping and per-epoch validation F1
- **`RLAdapter` + `RLMonitor`** — trains an SB3 agent, evaluates it, tracks reward trend over a 20-episode window and retrains adaptively
- **`DriftDetector`** — per-feature KS-test, RBF-kernel MMD and PSI, rolled up into a `none` / `mild` / `moderate` / `severe` severity

---

## Results — Committed Notebook Run

Every number below comes from the saved outputs of `Mahoraga_Framework-2.ipynb` (one seeded run on Colab, seed 42).

### Tabular and deep learning demos

| Run | Model | Dataset | Metric | Best val score | Production ready | Confidence |
|-----|-------|---------|--------|----------------|------------------|------------|
| `demo_sklearn_classification()` | `RandomForestClassifier` + random search | Breast Cancer | F1 | 0.9649 | True | high |
| `demo_pytorch_classification()` | `PyTorchMLP` [128, 64, 32] | Breast Cancer | F1 | 0.9825 | True | high |
| `demo_sklearn_regression()` | `RandomForestRegressor` + random search | California Housing | R² | 0.7987 | False | medium |
| `demo_pytorch_cnn_tabular()` | `PyTorchCNN` (1D) | Breast Cancer | F1 | 0.9655 | True | high |
| Full pipeline (Cell 12) | Bayesian-tuned Random Forest → `Mahoraga.run` | Breast Cancer | F1 | 0.9691 | True | high |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo_scores-dark.png">
  <img alt="Bar chart of best validation score per Mahoraga run: MLP 0.9825, Bayesian RF pipeline 0.9691, 1D-CNN 0.9655, Random Forest 0.9649 on Breast Cancer (F1), and Random Forest 0.7987 on California Housing (R²)" src="assets/demo_scores-light.png" width="100%">
</picture>

- The **California Housing** run is where the diagnostics earned their keep: `DiagnosticEngine` flagged `overfitting` in iterations 1 and 2 and `overfitting` + `stagnant_learning` in iteration 3, early stopping ended the session, and the model was correctly **not** marked production-ready.
- The Bayesian search in the full pipeline selected `n_estimators=150, max_depth=12, min_samples_split=12, min_samples_leaf=5, max_features='sqrt'`.
- Breast Cancer validation splits are small (91 samples in the demos, 85 in the full pipeline), so differences in the third decimal between the four classifiers are within noise.

### Drift detection

| Comparison | KS features drifted | PSI > 0.2 features | MMD | Severity |
|------------|---------------------|--------------------|-----|----------|
| California Housing — reference vs clean held-out split | 0 / 8 | 0 / 8 | 0.00424 | none |
| California Housing — reference vs shifted split (+ N(2, 1.5) noise) | 8 / 8 | 8 / 8 | 0.03972 | severe |
| Full pipeline — validation vs test + N(0, 1) noise (Breast Cancer) | — | 21 / 30 | 0.02361 | severe |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/drift_detection-dark.png">
  <img alt="Three small bar charts comparing a clean and a shifted California Housing split: KS test flags 0 vs 8 of 8 features, PSI flags 0 vs 8 of 8, and MMD rises from 0.00424 to 0.03972" src="assets/drift_detection-light.png" width="100%">
</picture>

### Reinforcement learning and NLP

| Demo | Result | Note |
|------|--------|------|
| `demo_rl_loop()` — PPO on CartPole-v1 | Mean reward 498.95 ± 4.58 (min 479, max 500) over the last 20 of 30 evaluation episodes; no open issues | `RLMonitor` raised `reward_stagnation` in round 2, so `adaptive_retrain()` reset the policy and retrained before the final evaluation |
| `demo_nlp_classification()` — DistilBERT on IMDb | Training loss 0.266 → 0.017 over 2 epochs; test F1 1.0000 on 100 reviews | An end-to-end pipeline check, not a sentiment benchmark: the first rows of the HuggingFace IMDb splits share one label, so the demo's slices are single-class. The usage example below shuffles first |

---

## File Structure

```
Mahoraga/
│
├── Mahoraga_Framework-2.ipynb       # Unified notebook — the whole framework, demos and saved outputs
│   ├── Part 1 — Core framework
│   │   ├── MahoragaConfig           # Config dataclass
│   │   ├── DiagnosticReport         # Per-iteration diagnosis record
│   │   ├── ModelAdapter             # Abstract base
│   │   ├── SklearnAdapter           # Sklearn wrapper
│   │   ├── PyTorchAdapter           # PyTorch training loop
│   │   ├── PyTorchMLP               # MLP architecture
│   │   ├── PyTorchCNN               # 1D CNN architecture
│   │   ├── PerformanceEvaluator     # Multi-metric evaluation
│   │   ├── DiagnosticEngine         # Issue detection
│   │   ├── StrategyEngine           # Intervention logic
│   │   ├── TuningEngine             # Random + grid search
│   │   └── Mahoraga                 # Central orchestrator
│   ├── Part 2 — Bayesian tuning + NLP
│   │   ├── BayesianTuningEngine     # Optuna TPE + MedianPruner
│   │   ├── NLPTransformerAdapter    # HuggingFace adapter
│   │   └── *_param_suggester*       # Search spaces for sklearn + PyTorch
│   ├── Part 3 — RL + drift detection
│   │   ├── RLAdapter                # SB3 PPO / A2C / DQN wrapper
│   │   ├── RLMonitor                # Reward trend + issue tracking
│   │   └── DriftDetector            # KS-test + MMD + PSI
│   ├── Part 4 — Reports + API
│   │   ├── MahoragaPDFReport        # fpdf2 multi-section PDF
│   │   ├── WandBReporter            # W&B dashboard logging
│   │   └── build_fastapi_app        # /health /optimize /diagnose (+ run_api_server)
│   ├── Colab runner                 # COLAB_* cell templates
│   └── Demos A–G + full pipeline    # Runnable demo cells
│
├── assets/
│   ├── architecture.mmd             # Mermaid source of the architecture diagram
│   ├── architecture-light.png       # Architecture diagram, light theme (+ .svg)
│   ├── architecture-dark.png        # Architecture diagram, dark theme (+ .svg)
│   ├── optimization-loop.mmd        # Mermaid source of the run() loop diagram
│   ├── optimization-loop-light.png  # Loop diagram, light theme (+ .svg)
│   ├── optimization-loop-dark.png   # Loop diagram, dark theme (+ .svg)
│   ├── demo_scores-light.png        # Best validation score per run
│   ├── demo_scores-dark.png
│   ├── drift_detection-light.png    # KS / PSI / MMD, clean vs shifted
│   └── drift_detection-dark.png
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart — Google Colab

The fastest way to run everything is the unified notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KartikPalsetty/Mahoraga/blob/main/Mahoraga_Framework-2.ipynb)

**Step 1** — Open the notebook with the badge above. Switch to a T4 GPU runtime (Runtime → Change runtime type) for the NLP and PyTorch demos.

**Step 2** — Run the first code cell to install all dependencies:
```python
!pip install scikit-learn torch numpy pandas scipy optuna fpdf2 -q
!pip install transformers datasets gymnasium stable-baselines3 -q
!pip install fastapi uvicorn pyngrok nest_asyncio wandb -q
```

**Step 3** — Run the four framework cells: Part 1 (core), Part 2 (Bayesian + NLP), Part 3 (RL + drift) and Part 4 (reports + API).

> The notebook was developed with each part also saved as a module (`mahoraga.py`, `mahoraga_part2.py`, …) in `/content`. In a fresh runtime those files do not exist, so skip the small helper cells that `import` or `exec(open(...))` them, and delete the three `from mahoraga… import *` lines at the top of the Part 3 cell — the classes are already defined by the cells above it. `demo_bayesian_tuning()` imports from `mahoraga.py` too and only logs a warning without it; the full pipeline in Cell 12 runs the same Bayesian search directly.

**Step 4** — Run any demo cell (A–G) independently, or run the full end-to-end pipeline in Cell 12: Bayesian tuning → Mahoraga loop → drift check → PDF download. Colab shows only warnings by default; run `logging.getLogger("mahoraga").setLevel(logging.INFO)` to see the per-iteration log.

---

## Quickstart — Local

```bash
git clone https://github.com/KartikPalsetty/Mahoraga.git
cd Mahoraga
pip install -r requirements.txt jupyter
jupyter notebook Mahoraga_Framework-2.ipynb
```

Follow Steps 3–4 above. The PDF demos write to `/content/` (Colab's working directory), so create a writable `/content` folder or change the `output_path` arguments when running locally.

---

## Usage Examples

All examples assume the Part 1–4 cells have been run in the same session, so every class is in scope.

### Sklearn Classification

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val   = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

config  = MahoragaConfig(task_type="binary_classification", max_iterations=4, domain="tabular")
model   = RandomForestClassifier(n_estimators=100, random_state=42)
adapter = SklearnAdapter(model, task_type="binary_classification")

mahoraga = Mahoraga(config)
summary  = mahoraga.run(
    adapter=adapter,
    X_train=X_train, y_train=y_train,
    X_val=X_val,     y_val=y_val,
    X_test=X_test,   y_test=y_test,
    param_space={"n_estimators": [80, 100, 150], "max_depth": [4, 6, 8, None]},  # optional random search
)
print(summary["best_score"], summary["detected_issues"], summary["next_actions"])
```

### Bayesian Hyperparameter Optimization

```python
config = MahoragaConfig(task_type="binary_classification", random_seed=42)

def adapter_factory():
    return SklearnAdapter(RandomForestClassifier(random_state=42), task_type="binary_classification")

tuner       = BayesianTuningEngine(config, n_trials=30)
best_params = tuner.optimize(
    adapter_factory=adapter_factory,
    param_suggester=sklearn_param_suggester_classification,
    X_train=X_train, y_train=y_train,
    X_val=X_val,     y_val=y_val,
)
tuner.importance_report()
```

### PyTorch MLP

```python
input_dim = X_train.shape[1]
mlp       = PyTorchMLP(input_dim=input_dim, hidden_dims=[128, 64, 32], output_dim=1, dropout=0.3)
adapter   = PyTorchAdapter(model=mlp, task_type="binary_classification", lr=1e-3, epochs=30)

config   = MahoragaConfig(task_type="binary_classification", max_iterations=3)
mahoraga = Mahoraga(config)
summary  = mahoraga.run(adapter=adapter, X_train=X_train, y_train=y_train,
                        X_val=X_val, y_val=y_val)
```

### NLP — IMDb Sentiment

```python
from datasets import load_dataset

dataset = load_dataset("imdb")
train   = dataset["train"].shuffle(seed=42).select(range(500))   # shuffle: the raw splits are sorted by label
test    = dataset["test"].shuffle(seed=42).select(range(100))
texts, labels = list(train["text"]), list(train["label"])

adapter = NLPTransformerAdapter(
    model_name="distilbert-base-uncased",
    num_labels=2,
    task_type="binary_classification",
    lr=2e-5,
    epochs=2,
)
adapter.fit(texts[:400], labels[:400], val_texts=texts[400:], val_labels=labels[400:])
preds = adapter.predict(list(test["text"]))
```

### Reinforcement Learning — CartPole

```python
rl     = RLAdapter(env_name="CartPole-v1", algorithm="PPO", total_timesteps=50_000)
result = rl.full_loop(n_rounds=3)
print(result["mean_reward"], result["issues"])
```

### Drift Detection

```python
detector = DriftDetector(significance=0.05)
report   = detector.full_report(X_reference, X_new)
print(report["overall_drift_severity"], report["mmd_score"], report["ks_summary"]["drift_fraction"])
```

### PDF Report

```python
pdf_path = MahoragaPDFReport.from_summary(
    summary,
    drift_report=report,
    output_path="mahoraga_report.pdf",
)
```

### REST API

```python
run_api_server(port=8000, use_ngrok=False)   # or use_ngrok=True with your own ngrok_auth_token

import requests, json

resp = requests.post("http://localhost:8000/optimize", json={
    "X_train": X_train.tolist(), "y_train": y_train.tolist(),
    "X_val":   X_val.tolist(),   "y_val":   y_val.tolist(),
    "task_type": "binary_classification",
    "max_iterations": 3,
}, timeout=120)

print(json.dumps(resp.json(), indent=2))
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Liveness check |
| POST | `/optimize` | Scale the payload, run a full Mahoraga loop with a Random Forest, return score, issues, interventions and test metrics |
| POST | `/diagnose` | Evaluate raw predictions, return metrics, issues and a confusion matrix |

Swagger UI is available at `http://localhost:8000/docs` when the server is running.

---

## Detected Issues and Interventions

| Detected Issue | Trigger | Recommended interventions (priority order) |
|----------------|---------|--------------------------------------------|
| `overfitting` | train − val score > `overfitting_threshold` | Increase regularization → add dropout → reduce model complexity → increase weight decay (PyTorch) |
| `underfitting` | val score < `underfitting_threshold` | Increase capacity → reduce regularization → train longer → lower LR (PyTorch) |
| `suspicious_train_underperformance` | val beats train by more than 0.03 | Flag only |
| `stagnant_learning` | last validation scores within 0.005 (sklearn) | Adjust LR schedule → switch optimizer → increase batch diversity |
| `exploding_gradients` | recent grad norm > 50 (PyTorch) | Reduce LR → tighten gradient clipping |
| `vanishing_gradients` | recent grad norm < 1e-5 (PyTorch) | Increase LR → residual connections → BatchNorm |
| `class_imbalance_effects` | any per-class recall < 0.4 | Class weights → oversample minority → adjust decision threshold |
| `reward_degradation` (RL) | reward trend slope < −0.5 | Halve the learning rate |
| `reward_stagnation` (RL) | reward std < 0.01 over a full 20-episode window | Reset the policy and retrain for 50% of the timesteps; reward-shaping advice |
| `policy_entropy_collapse` (RL) | mean entropy < 0.05 | Reset the policy; advice to raise `ent_coef` |
| Data drift | KS fraction > 0.3, MMD > 0.1 or > 2 PSI features above 0.2 | Flag severity (`severe` / `moderate` / `mild`) |

`StrategyEngine.apply()` has concrete rules for `increase_regularization` (sklearn `C` / `alpha`), `reduce_model_complexity` (`max_depth` / `n_estimators`), `apply_class_weights` (sklearn `class_weight`), and for `PyTorchAdapter`: `train_longer`, `lower_learning_rate`, `reduce_learning_rate`, `increase_weight_decay` and `switch_optimizer`. Each iteration, `Mahoraga.run` applies the top-ranked recommendation; the rest are logged together with `architecture_advice()` for the configured domain.

---

## Demo Functions

| Function | What it runs |
|----------|-------------|
| `demo_sklearn_classification()` | Random Forest on Breast Cancer, with a Logistic Regression baseline and before/after comparison |
| `demo_pytorch_classification()` | MLP on Breast Cancer |
| `demo_sklearn_regression()` | Random Forest on California Housing, with a baseline and before/after comparison |
| `demo_pytorch_cnn_tabular()` | 1D CNN on tabular features |
| `demo_bayesian_tuning()` | Optuna TPE on Breast Cancer |
| `demo_nlp_classification()` | DistilBERT on IMDb sentiment |
| `demo_rl_loop()` | PPO on CartPole-v1 |
| `demo_drift_detection()` | KS + MMD + PSI on California Housing |
| `demo_pdf_report()` | PDF report generation |
| `demo_wandb_logging()` | W&B dashboard logging |
| `demo_api_server()` | FastAPI server + ngrok tunnel |

---

## Configuration

```python
MahoragaConfig(
    task_type             = "binary_classification",  # or "multiclass_classification" / "regression"
    random_seed           = 42,
    max_iterations        = 5,
    early_stopping_patience = 3,
    overfitting_threshold = 0.08,   # train-val gap above this flags overfitting
    underfitting_threshold= 0.60,   # val score below this flags underfitting
    target_metric         = "f1",
    verbose               = True,
    domain                = "tabular",  # or "cnn" / "nlp" / "rl"
)
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `scikit-learn` | Sklearn adapters, metrics, datasets |
| `torch` | PyTorch MLP, CNN, training loops |
| `numpy` + `pandas` | Array handling |
| `optuna` | Bayesian hyperparameter optimization |
| `transformers` | HuggingFace NLP adapter |
| `datasets` | HuggingFace dataset loading |
| `gymnasium` | RL environments |
| `stable-baselines3` | PPO, A2C, DQN agents |
| `scipy` | KS-test and reward-trend regression |
| `fpdf2` | PDF report generation |
| `wandb` | Experiment tracking dashboard |
| `fastapi` + `pydantic` + `uvicorn` | REST API server |
| `pyngrok` | Public URL tunnel in Colab |
| `nest_asyncio` | Jupyter asyncio compatibility |

All of them are listed in [`requirements.txt`](requirements.txt).

---

## Honest Design Constraints

Mahoraga is presented as an **adaptive experimental framework**, not a silver bullet:

- It does not guarantee improvement on every model or dataset
- Interventions are heuristic — they are informed suggestions, not proofs
- `Mahoraga.run` applies only the top-ranked recommendation each iteration. When that recommendation has no rule for the adapter (for example `increase_regularization` on a Random Forest, which has no `C` or `alpha`), the iteration diagnoses without changing parameters — which is what happened in the California Housing run above
- The per-class recall check in `DiagnosticEngine.diagnose()` currently calls `predict` without validation features, so `class_imbalance_effects` is not raised yet (see Roadmap)
- `NLPTransformerAdapter` and `RLAdapter` run their own training and monitoring loops; they are not yet driven by `Mahoraga.run`
- `RLAdapter.evaluate()` records rewards and episode length only, so the entropy-collapse and policy-loss detectors in `RLMonitor` stay idle with SB3 out of the box. The stagnation rule (reward std < 0.01) also fires when an agent is consistently at the CartPole cap of 500
- Reported results are single seeded runs on small public datasets; the Breast Cancer validation splits hold 85–91 samples
- `demo_pdf_report()` and `demo_wandb_logging()` use a built-in example summary when called without one — those values are placeholders, not results
- The NLP adapter downloads ~250 MB on first run (DistilBERT weights)
- The RL adapter requires `gymnasium` and `stable-baselines3`
- PDF generation falls back to ASCII-safe Helvetica if the DejaVu font cannot be downloaded (as happened in the committed run)
- The REST API runs uvicorn in a background daemon thread with `nest_asyncio` to avoid Jupyter event loop conflicts

---

## Extending Mahoraga

**Add a new model adapter:**
```python
class MyCustomAdapter(ModelAdapter):
    def fit(self, X_train, y_train, X_val=None, y_val=None): ...
    def predict(self, X): ...
    def predict_proba(self, X): ...
    def get_params(self): ...
    def set_params(self, params): ...
    def clone(self): ...
```

**Add a new intervention:**
```python
# In StrategyEngine.apply()
if recommendation == "my_custom_intervention" and isinstance(adapter, MyCustomAdapter):
    adapter.set_params({"my_param": new_value})
    return True
```

**Add a new diagnostic:**
```python
# In DiagnosticEngine.diagnose()
if some_custom_condition:
    report.issues.append("my_custom_issue")
```

---

## Roadmap

- [ ] Package the framework as an importable `mahoraga/` module so the notebook and local scripts share one source
- [ ] Pass validation features into the per-class recall check so `class_imbalance_effects` fires
- [ ] Apply the highest-ranked recommendation that has a rule for the adapter, instead of only the first
- [ ] Route `NLPTransformerAdapter` and `RLAdapter` through the `Mahoraga` orchestrator
- [ ] Bayesian optimization with full Optuna dashboard integration
- [ ] ONNX export for production deployment
- [ ] Vision transformer adapter (ViT)
- [ ] Federated learning support
- [ ] Automated feature engineering suggestions
- [ ] Streamlit dashboard for real-time training monitoring
- [ ] Docker container for the FastAPI server
- [ ] Multi-GPU training support in PyTorchAdapter
- [ ] LLM fine-tuning adapter (LoRA / QLoRA)

---

## License

MIT License — free to use, modify, and distribute with attribution. See [`LICENSE`](LICENSE).

---

## Citation

If you use Mahoraga in your research or project, please reference it as:

```
Kartik Palsetty. Mahoraga: Adaptive Meta-Learning and Model Optimization Framework (2026).
https://github.com/KartikPalsetty/Mahoraga
```

---

*Mahoraga is an experimental research framework. It is designed to be a starting point for structured model improvement, not a production-grade AutoML platform.*
