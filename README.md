# Mahoraga — Adaptive Meta-Learning & Model Optimization Framework

> An intelligent self-adaptive AI improvement engine that monitors training behaviour, diagnoses weaknesses, and applies targeted interventions across multiple AI domains — without claiming to be magic.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.x-green)
![License](https://img.shields.io/badge/license-MIT-brightgreen)
![Colab](https://img.shields.io/badge/Google%20Colab-Ready-yellow)

---

## What Is Mahoraga

Mahoraga is a modular, extensible research framework that wraps any machine learning or deep learning pipeline and makes it better through structured diagnosis and intervention. It acts like an **AI coach for another AI model** — observing how a model trains, identifying what is going wrong, and applying targeted fixes automatically.

It does not guarantee improvements on every pipeline. It is an adaptive experimental framework designed to give you a systematic way to diagnose and act on model weaknesses rather than retraining blindly.

### Domains Covered

| Domain | Support |
|--------|---------|
| Tabular ML | Sklearn classifiers and regressors |
| Deep Learning | PyTorch MLP, CNN, custom architectures |
| NLP | HuggingFace Transformers (DistilBERT, BERT, etc.) |
| Reinforcement Learning | Stable-Baselines3 (PPO, A2C, DQN) |
| Drift Detection | KS-test, MMD, PSI |
| Hyperparameter Tuning | Random search, Grid search, Bayesian (Optuna) |

---

## Architecture

Mahoraga is built around five coordinated subsystems controlled by a central orchestrator:

```
┌─────────────────────────────────────────────────────┐
│                    Mahoraga                         │
│               (Central Orchestrator)                │
└──────┬──────────┬──────────┬──────────┬─────────────┘
       │          │          │          │
       ▼          ▼          ▼          ▼
 ModelAdapter  Evaluator  Diagnostics  Strategy
               Engine     Engine       Engine
       │                               │
       ▼                               ▼
  SklearnAdapter              TuningEngine
  PyTorchAdapter              BayesianTuner
  NLPAdapter                  DriftDetector
  RLAdapter                   RLMonitor
```

### Five Core Subsystems

**1. ModelAdapter** — Abstract interface implemented by four concrete adapters:
- `SklearnAdapter` — wraps any scikit-learn estimator
- `PyTorchAdapter` — full training loop with gradient clipping, cosine LR scheduling, grad norm tracking
- `NLPTransformerAdapter` — HuggingFace sequence classification with warmup scheduling
- `RLAdapter` — Stable-Baselines3 with episode monitoring and adaptive retraining

**2. PerformanceEvaluator** — Auto-selects metrics by task type:
- Binary classification: Accuracy, Precision, Recall, F1, ROC-AUC, Log-loss, MCC, ECE
- Multiclass: F1-macro, F1-weighted, ROC-AUC (OvR), Log-loss, MCC
- Regression: RMSE, MAE, R²

**3. DiagnosticEngine** — Detects:
- Overfitting, underfitting, stagnant learning
- Vanishing / exploding gradients
- Class imbalance effects
- Data drift (KS-test, MMD, PSI)
- High-confidence misclassifications

**4. StrategyEngine** — Maps detected issues to interventions and applies them:
- Regularization tuning, dropout adjustment, optimizer switching
- Learning rate reduction, weight decay scaling
- Class weight balancing, architecture-level advice per domain

**5. TuningEngine** — Three search strategies:
- Random search with adaptive space narrowing
- Grid search
- Bayesian optimization via Optuna TPE with MedianPruner

---

## File Structure

```
mahoraga/
│
├── mahoraga.py                  # Part 1 — Core framework
│   ├── MahoragaConfig           # Config dataclass
│   ├── ModelAdapter             # Abstract base
│   ├── SklearnAdapter           # Sklearn wrapper
│   ├── PyTorchAdapter           # PyTorch training loop
│   ├── PyTorchMLP               # MLP architecture
│   ├── PyTorchCNN               # 1D CNN architecture
│   ├── PerformanceEvaluator     # Multi-metric evaluation
│   ├── DiagnosticEngine         # Issue detection
│   ├── StrategyEngine           # Intervention logic
│   ├── TuningEngine             # Random + grid search
│   └── Mahoraga                 # Central orchestrator
│
├── mahoraga_part2.py            # Part 2 — Bayesian tuning + NLP
│   ├── BayesianTuningEngine     # Optuna TPE + MedianPruner
│   ├── NLPTransformerAdapter    # HuggingFace adapter
│   └── param suggesters         # For sklearn + PyTorch
│
├── mahoraga_part3.py            # Part 3 — RL + Drift detection
│   ├── RLAdapter                # SB3 PPO/A2C/DQN wrapper
│   ├── RLMonitor                # Reward + entropy tracking
│   └── DriftDetector            # KS-test + MMD + PSI
│
├── mahoraga_part4_v4.py         # Part 4 — Reports + API
│   ├── MahoragaPDFReport        # fpdf2 multi-section PDF
│   ├── WandBReporter            # W&B dashboard logging
│   └── FastAPI app              # /optimize /diagnose /health
│
├── mahoraga_colab_runner.py     # Colab cell templates
├── Mahoraga_Framework.ipynb     # Unified notebook (all parts)
└── README.md                    # This file
```

---

## Quickstart — Google Colab

The fastest way to run everything is the unified notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

**Step 1** — Upload `Mahoraga_Framework.ipynb` to Google Colab

**Step 2** — Run Cell 1 to install all dependencies:
```python
!pip install scikit-learn torch numpy pandas scipy optuna fpdf2 -q
!pip install transformers datasets gymnasium stable-baselines3 -q
!pip install fastapi uvicorn pyngrok nest_asyncio wandb -q
```

**Step 3** — Run Cells 2 through 6 to load all framework code

**Step 4** — Run any demo cell independently, or run the full end-to-end pipeline in Cell 12

---

## Quickstart — Local / File-Based

```bash
pip install scikit-learn torch numpy pandas scipy optuna fpdf2
pip install transformers datasets gymnasium stable-baselines3
pip install fastapi uvicorn pyngrok wandb
```

```python
import sys
sys.path.insert(0, '/path/to/mahoraga')

from mahoraga import *
from mahoraga_part2 import *
from mahoraga_part3 import *
from mahoraga_part4_v4 import *
```

---

## Usage Examples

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
)
print(summary)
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

dataset     = load_dataset("imdb")
train_texts = dataset["train"]["text"][:500]
train_labels= dataset["train"]["label"][:500]

adapter = NLPTransformerAdapter(
    model_name="distilbert-base-uncased",
    num_labels=2,
    task_type="binary_classification",
    lr=2e-5,
    epochs=2,
)
adapter.fit(train_texts, train_labels)
```

### Reinforcement Learning — CartPole

```python
rl = RLAdapter(env_name="CartPole-v1", algorithm="PPO", total_timesteps=50_000)
rl.full_loop(n_rounds=3)
```

### Drift Detection

```python
detector = DriftDetector(significance=0.05)
report   = detector.full_report(X_reference, X_new)
print(report["overall_drift_severity"])
```

### PDF Report

```python
pdf_path = MahoragaPDFReport.from_summary(
    summary,
    drift_report=drift_report,
    output_path="mahoraga_report.pdf",
)
```

### REST API

```python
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
| POST | `/optimize` | Run full Mahoraga loop on a dataset payload |
| POST | `/diagnose` | Evaluate raw predictions, return metrics and issues |

Swagger UI is available at `http://localhost:8000/docs` when the server is running.

---

## Detected Issues and Interventions

| Detected Issue | Automatic Intervention |
|----------------|----------------------|
| Overfitting | Increase regularization, reduce model complexity, add dropout |
| Underfitting | Increase capacity, reduce regularization, train longer |
| Stagnant learning | Switch optimizer, adjust LR schedule |
| Exploding gradients | Reduce LR, tighten gradient clipping |
| Vanishing gradients | Increase LR, recommend BatchNorm |
| Class imbalance | Apply class weights, recommend SMOTE |
| Reward stagnation (RL) | Reset policy, apply reward shaping advice |
| Entropy collapse (RL) | Increase entropy coefficient |
| Data drift | Flag severity via KS / MMD / PSI scores |

---

## Demo Functions

| Function | What it runs |
|----------|-------------|
| `demo_sklearn_classification()` | Random Forest on Breast Cancer |
| `demo_pytorch_classification()` | MLP on Breast Cancer |
| `demo_sklearn_regression()` | Random Forest on California Housing |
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
| `optuna` | Bayesian hyperparameter optimization |
| `transformers` | HuggingFace NLP adapter |
| `datasets` | HuggingFace dataset loading |
| `gymnasium` | RL environments |
| `stable-baselines3` | PPO, A2C, DQN agents |
| `scipy` | KS-test for drift detection |
| `fpdf2` | PDF report generation |
| `wandb` | Experiment tracking dashboard |
| `fastapi` + `uvicorn` | REST API server |
| `pyngrok` | Public URL tunnel in Colab |
| `nest_asyncio` | Jupyter asyncio compatibility |

---

## Honest Design Constraints

Mahoraga is presented as an **adaptive experimental framework**, not a silver bullet:

- It does not guarantee improvement on every model or dataset
- Interventions are heuristic — they are informed suggestions, not proofs
- The NLP adapter downloads ~250 MB on first run (DistilBERT weights)
- The RL adapter requires `gymnasium` and `stable-baselines3` which are optional
- PDF generation falls back to ASCII-safe Helvetica if the DejaVu font cannot be downloaded
- The REST API runs in a subprocess to avoid Jupyter event loop conflicts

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

MIT License — free to use, modify, and distribute with attribution.

---

## Citation

If you use Mahoraga in your research or project, please reference it as:

```
Mahoraga: Adaptive Meta-Learning and Model Optimization Framework (2025)
https://github.com/yourusername/mahoraga
```

---

*Mahoraga is an experimental research framework. It is designed to be a starting point for structured model improvement, not a production-grade AutoML platform.*
