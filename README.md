# EchoNext SHD: Multimodal AI Framework for ECG-Based Detection of Structural Heart Disease

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15%2B-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.170%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB.svg)](https://react.dev/)
[![Tests](https://img.shields.io/badge/Tests-38%20Passed-brightgreen.svg)]()

A standalone, production-ready research platform and interactive clinical dashboard implementing deep multimodal neural networks for screening echocardiogram-confirmed **Structural Heart Disease (SHD)** from standard 12-lead electrocardiogram (ECG) waveforms and routine tabular measurements.

Ground truth labels and trained weights are derived from the **EchoNext** cohort (PhysioNet v1.1.1, Beth Israel Deaconess Medical Center, $N=100,000$ paired records).

---

## ⚠️ Mandatory Research-Use Disclaimer

> **RESEARCH USE ONLY.**  
> This application and its exported reports provide experimental neural network predictions for **research and educational purposes only**. It is not a medical device, is not cleared by regulatory agencies, is not intended to diagnose, exclude, or treat disease, and **must not be used as the sole basis for clinical decisions**.
>
> All condition targets are experimental multi-label classification phenotypes derived from echocardiography text reports, not confirmed clinical diagnoses.

---

## Target Phenotypes (Exact Multi-Label Order)

The neural network outputs six independent probabilities via a multi-label sigmoid classification head, strictly preserving the original research target ordering:

| Index | Target Key | Full Phenotype Description | Validation Threshold ($\theta$) |
| :---: | :--- | :--- | :---: |
| **0** | `AS` | Aortic stenosis, moderate or greater | `0.1519` |
| **1** | `MR` | Mitral regurgitation, moderate or greater | `0.2445` |
| **2** | `LVH` | LVH phenotype with wall thickness $\ge 13\text{ mm}$ | `0.3588` |
| **3** | `Reduced_LVEF` | Reduced left ventricular ejection fraction $\le 45\%$ | `0.2670` |
| **4** | `Pulm_HTN` | Pulmonary hypertension with PASP $\ge 45\text{ mmHg}$ | `0.3116` |
| **5** | `Any_SHD` | Any structural heart disease composite | `0.5183` |

*Note: Decision thresholds are validation-derived ($N=4,626$) using Youden's $J = \text{TPR} - \text{FPR}$ statistic. They represent experimental research operating points and are not diagnostic cutoffs.*

---

## Project Structure & Architecture

```text
echonext-shd-app/
├── app.py                     # FastAPI + React launcher entrypoint (previous Streamlit UI backed up at app.py.bak)
├── app.py.bak                 # Backup of the original Streamlit frontend
├── api.py                     # FastAPI backend wrapping inference, saliency, validation & reporting
├── sample_profiles.py         # Deterministic synthetic benchmark patient profiles
├── frontend/                  # React + Vite + Tailwind + Three.js + GSAP + Plotly web frontend
├── models.py                  # PyTorch HeartNet, ResNet ECGCNN, Tabular MLPs, Transformer Fusion
├── preprocessing.py           # 12-lead ECG tensor formatting & tabular feature encoding
├── validation.py              # Configuration validation, schema integrity & bounds checking
├── inference.py               # Single-model & 5-model ensemble inference engine (cached)
├── visualization.py           # Plotly figure helpers (kept for compatibility)
├── reporting.py               # Non-identifying PDF and CSV report export generators
├── requirements.txt           # Verified Python package dependencies
├── README.md                  # Complete system documentation & usage guide
│
├── config/                    # Research configurations & validation thresholds
│   ├── model_config.json      # Model specifications & label definitions
│   ├── thresholds.json        # Single-model (multimodal_cnn_full_s3) validation thresholds
│   └── ensemble_thresholds.json # 5-model ensemble validation thresholds
│
├── checkpoints/               # Trained PyTorch model checkpoints (.pt)
│   ├── multimodal_cnn_full_s3.pt  # Primary recommended model (Test Macro-AUROC: 0.840)
│   ├── cnn_ecg_only.pt
│   ├── cnn_ecg_demo.pt
│   ├── multimodal_cnn_full.pt
│   ├── multimodal_cnn_full_s2.pt
│   ├── multimodal_transformer_full.pt
│   ├── tabular_only.pt
│   └── transformer_ecg_only.pt
│
├── research/                  # Original Jupyter research notebook
│   └── EchoNext_Multimodal_SHD1.ipynb
│
├── research_results/          # Verified evaluation CSVs, training curves & probability arrays
│   ├── summary_test.csv       # 8-model architecture comparison & ablation metrics
│   ├── ensemble_metrics.csv   # Per-target held-out test performance (N=5,442)
│   ├── ensemble_vs_best.csv   # Head-to-head comparison: Single best vs. 5-model ensemble
│   ├── subgroup_auroc.csv     # Demographic fairness auditing (Sex, Age, Setting, Race)
│   └── multimodal_cnn_full_s3_history.json # 12-epoch training loss and validation AUROC
│
└── tests/                     # Automated pytest verification suite (38 tests)
    ├── test_api.py            # FastAPI endpoints & inference parity verification
    ├── test_validation.py     # Configuration, label count, and threshold provenance tests
    ├── test_preprocessing.py  # 12-lead waveform validation, tabular missingness & bounds
    ├── test_inference.py      # Checkpoint loading, caching, eval mode, saliency & notebook parity
    ├── test_thresholds.py     # Threshold separation rule & deterministic classification tests
    └── test_reporting.py      # Non-identifying PDF & CSV export verification
```

---

## Installation & Setup

### 1. Prerequisites
- **Python Version:** Python 3.10, 3.11, 3.12, or 3.13.
- **Operating System:** Windows, macOS, or Linux.
- **Hardware:** CPU supported out-of-the-box; CUDA GPU auto-detected if available.

### 2. Environment Setup
Clone the repository and create an isolated virtual environment:

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
Install all pinned dependencies from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

---

## File Placement & Checkpoints

Ensure trained weights and JSON configuration files reside in their designated directories:

1. **Model Checkpoints (`checkpoints/`):**
   The primary checkpoint `multimodal_cnn_full_s3.pt` (and optional ensemble members) must be placed directly in `checkpoints/`.
2. **Configuration Files (`config/`):**
   `model_config.json`, `thresholds.json`, and `ensemble_thresholds.json` must be located in `config/`.
3. **Research Results (`research_results/`):**
   Evaluation artifacts (`summary_test.csv`, `ensemble_metrics.csv`, etc.) must be placed in `research_results/` for dashboard metric display.

---

## Starting the Application

Launch the FastAPI backend and built React web application:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
# or: .\.venv\Scripts\python.exe app.py
```

Open your browser at `http://127.0.0.1:8000`.

For frontend development with hot-reload, keep Uvicorn running on port `8000` and run `npm run dev` inside `frontend/` (`http://localhost:5173`).

### Dashboard Navigation Guide:
- **1. Dashboard:** Executive overview displaying active model version, test macro-AUROC, architecture comparison graph, and held-out test cohort benchmarks.
- **2. New ECG Analysis:** Upload `.npy` 12-lead ECG waveforms (shape `(12, 2500)`), enter clinical features (with missing conduction interval toggles), inspect the pre-inference waveform, and click **Analyze ECG**. Quick-load buttons allow 1-click testing of pre-configured clinical profiles.
- **3. Results:** Comprehensive results dashboard featuring top KPI summary cards, a 6-target horizontal probability chart (0–100% scale), validation decision threshold markers, structured findings table, interactive post-inference waveform viewer, experimental Gradient $\times$ Input saliency explainability, and downloadable PDF/CSV reports.
- **4. Model Information:** Deep architectural overview of `HeartNet`, ablation benchmark tables, single vs. ensemble comparisons, held-out test set performance, demographic fairness auditing, and 12-epoch training loss curves.
- **5. About the Research:** Study cohort summary, train/val/test split counts, multi-label loss design, and transparent clinical limitations.

---

## Running the Automated Test Suite

Run the full pytest automated test suite across all 5 verification modules:

```powershell
pytest -v
```

All **38 tests** must pass:
- `tests/test_api.py`: Verifies FastAPI endpoints, `.npy` upload validation, PDF/CSV exports, benchmarks, and single/ensemble prediction parity.
- `tests/test_validation.py`: Verifies configuration keys, label ordering, and threshold provenance.
- `tests/test_preprocessing.py`: Validates 12-lead shape enforcement, NaN/Inf rejection, transposed `(2500, 12)` rejection, and tabular feature group encoding with missingness indicators.
- `tests/test_inference.py`: Validates single-model and ensemble inference, model caching, eval mode enforcement, Gradient $\times$ Input saliency, and **prediction parity against the original notebook**.
- `tests/test_thresholds.py`: Verifies deterministic classification and strict separation between single-model and ensemble thresholds.
- `tests/test_reporting.py`: Validates non-identifying reference generation, PDF binary output, and CSV formatting without personal identifiers.

---

## Reproducing the Notebook Inference-Parity Test

To verify that the application inference engine produces mathematically identical outputs to the original research notebook forward pass, run:

```powershell
pytest -v tests/test_inference.py -k test_prediction_parity_against_notebook_pipeline
```

### How the Parity Test Works:
1. Re-instantiates the raw notebook forward pass pipeline from `EchoNext_Multimodal_SHD1.ipynb` using `multimodal_cnn_full_s3.pt` on CPU.
2. Constructs the exact raw tensor dictionaries `demo`, `rates`, `intervals`, and `setting` manually using the notebook's `build_tab()` logic.
3. Computes reference sigmoid probabilities `ref_probs`.
4. Runs the production application engine via `InferenceEngine.predict_single()` on the identical test fixture.
5. Asserts that the maximum absolute numerical discrepancy across all six targets satisfies:
   $$\max_{j} |p_{\text{app}}^{(j)} - p_{\text{ref}}^{(j)}| < 10^{-6}$$
   *(Observed discrepancy: $\le 10^{-7}$, representing standard floating-point precision).*

---

## Optional Research Dataset Verification

The full EchoNext dataset ($N=100,000$ paired records, ~22 GB compressed ZIP) is **not bundled** into this application repository to keep the deployment lightweight.

- **Standalone Operation:** The application does **not** require the 22 GB dataset for daily inference, previewing waveforms, running the 33 automated tests, or inspecting research benchmarks.
- **Optional Batch Retraining/Verification:** If reproducing the training split from scratch or evaluating across the full 100k cohort, place the uncompressed dataset folder outside the application workspace (e.g. at `../EchoNext_data/`) and configure the path in `research/EchoNext_Multimodal_SHD1.ipynb`.

---

## Clinical & Technical Limitations

1. **Screening and Triage Aid:** EchoNext is designed as a non-invasive screening tool to identify patients who may benefit from prioritized transthoracic echocardiography (TTE), not as a substitute for cardiologist imaging review.
2. **Single-Center Retrospective Data:** The model was trained on historical data from Beth Israel Deaconess Medical Center. Performance may vary on external populations, different demographics, or alternative ECG hardware manufacturers.
3. **Derived Text Ground Truth:** Diagnostic labels were extracted from semi-structured echocardiography text reports rather than direct expert annotation of ultrasound video loops.
4. **Attribution Explainability Scope:** The Gradient $\times$ Input saliency viewer highlights time intervals with high gradient sensitivity; this is an experimental mathematical attribution, not a clinically proven causal mechanism.

#   E c h o n e x t - - - S t r u c t u r a l - H e a r t - D i e s e a s e  
 