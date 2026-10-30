"""Pytest suite for EchoNext SHD Inference Engine, caching, and notebook parity."""

from pathlib import Path
import numpy as np
import pytest
import torch

from inference import InferenceEngine, get_inference_engine
from models import build_model, EXPERIMENT_SPECS
from validation import EXPECTED_LABELS

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def inference_engine():
    """Module-scoped inference engine fixture (tests model caching and reuse)."""
    return get_inference_engine(base_dir=ROOT_DIR)


@pytest.fixture
def sample_patient_inputs():
    """Small deterministic test fixture representing a patient record."""
    rng = np.random.RandomState(42)
    waveform = rng.randn(12, 2500).astype(np.float32)
    clinical = {
        "age_at_ecg": 68.0,
        "sex": "female",
        "ventricular_rate": 84.0,
        "atrial_rate": 84.0,
        "pr_interval": 172.0,
        "qrs_duration": 96.0,
        "qt_corrected": 445.0,
        "location_setting": "inpatient"
    }
    return waveform, clinical


def test_single_model_inference_structure(inference_engine, sample_patient_inputs):
    """Verify output schema, probability range, and threshold application for single model."""
    waveform, clinical = sample_patient_inputs
    result = inference_engine.predict_single(waveform, clinical)

    assert result["model_type"] == "single"
    assert result["model_name"] == "multimodal_cnn_full_s3"
    assert result["checkpoint_file"] == "multimodal_cnn_full_s3.pt"

    probs = result["probabilities"]
    thresholds = result["thresholds"]
    classes = result["classifications"]

    assert list(probs.keys()) == EXPECTED_LABELS
    assert list(thresholds.keys()) == EXPECTED_LABELS
    assert list(classes.keys()) == EXPECTED_LABELS

    for lbl in EXPECTED_LABELS:
        p = probs[lbl]
        t = thresholds[lbl]
        c = classes[lbl]
        # Probabilities must be finite floats strictly between 0 and 1
        assert isinstance(p, float)
        assert 0.0 <= p <= 1.0
        assert not np.isnan(p) and not np.isinf(p)

        # Threshold check
        assert isinstance(t, float)
        assert 0.0 < t < 1.0

        # Classification must be True iff p >= t
        assert c == (p >= t)


def test_ensemble_inference_structure(inference_engine, sample_patient_inputs):
    """Verify output schema, probability range, and ensemble thresholds for 5-member ensemble."""
    waveform, clinical = sample_patient_inputs
    result = inference_engine.predict_ensemble(waveform, clinical)

    assert result["model_type"] == "ensemble"
    assert result["model_name"] == "ensemble"
    assert len(result["ensemble_members"]) == 5

    probs = result["probabilities"]
    thresholds = result["thresholds"]
    classes = result["classifications"]

    assert list(probs.keys()) == EXPECTED_LABELS
    for lbl in EXPECTED_LABELS:
        p = probs[lbl]
        t = thresholds[lbl]
        c = classes[lbl]
        assert 0.0 <= p <= 1.0
        assert c == (p >= t)


def test_model_caching(inference_engine):
    """Verify that models are loaded once and cached in memory for subsequent calls."""
    mgr = inference_engine.model_manager
    model1 = mgr.get_model("multimodal_cnn_full_s3")
    model2 = mgr.get_model("multimodal_cnn_full_s3")
    assert model1 is model2, "Model should be cached and reused across inference calls."


def test_model_in_eval_mode(inference_engine):
    """Verify that loaded models are in evaluation mode (dropout/batchnorm disabled)."""
    model = inference_engine.model_manager.get_model("multimodal_cnn_full_s3")
    assert not model.training, "Model must be in eval mode for inference."


def test_rejects_incompatible_ecg(inference_engine, sample_patient_inputs):
    """Verify that wrong dimensions or NaNs are rejected during inference."""
    _, clinical = sample_patient_inputs
    bad_waveform = np.random.randn(2500, 12).astype(np.float32)
    with pytest.raises(ValueError):
        inference_engine.predict_single(bad_waveform, clinical)

    nan_waveform = np.random.randn(12, 2500).astype(np.float32)
    nan_waveform[0, 0] = np.nan
    with pytest.raises(ValueError):
        inference_engine.predict_single(nan_waveform, clinical)


def test_rejects_missing_clinical_data(inference_engine, sample_patient_inputs):
    """Verify that missing required clinical fields raise error."""
    waveform, clinical = sample_patient_inputs
    incomplete = clinical.copy()
    del incomplete["age_at_ecg"]
    with pytest.raises(ValueError):
        inference_engine.predict_single(waveform, incomplete)


def test_missing_values_in_atrial_and_pr(inference_engine, sample_patient_inputs):
    """Verify that unmeasured atrial rate and PR interval execute successfully with missing flags."""
    waveform, clinical = sample_patient_inputs
    afib_patient = clinical.copy()
    afib_patient["atrial_rate"] = None
    afib_patient["pr_interval"] = 0.0

    result = inference_engine.predict_single(waveform, afib_patient)
    assert "probabilities" in result
    for lbl in EXPECTED_LABELS:
        assert 0.0 <= result["probabilities"][lbl] <= 1.0


def test_prediction_parity_against_notebook_pipeline(inference_engine):
    """Parity check: Verify that InferenceEngine produces identical output to the notebook pipeline.
    
    Uses identical checkpoint weights, input tensors, tabular stream grouping,
    and eval forward pass settings.
    """
    # Deterministic test fixture
    rng = np.random.RandomState(123)
    fixture_waveform = rng.randn(12, 2500).astype(np.float32)
    fixture_clinical = {
        "age_at_ecg": 76.0,
        "sex": "male",
        "ventricular_rate": 96.0,
        "atrial_rate": 96.0,
        "pr_interval": 192.0,
        "qrs_duration": 96.0,
        "qt_corrected": 517.0,
        "location_setting": "inpatient"
    }

    # 1. Direct Reference Notebook Execution (Step 6 / Step 12b in notebook)
    device = torch.device("cpu")
    spec = EXPERIMENT_SPECS["multimodal_cnn_full_s3"]
    ref_net = build_model(spec).to(device)
    ref_ckpt = ROOT_DIR / "checkpoints" / "multimodal_cnn_full_s3.pt"
    ref_net.load_state_dict(torch.load(ref_ckpt, map_location=device))
    ref_net.eval()

    # Direct tensor construction matching notebook build_tab()
    demo_t = torch.tensor([[76.0, 1.0]], dtype=torch.float32)
    rates_t = torch.tensor([[96.0, 96.0, 0.0]], dtype=torch.float32)
    intervals_t = torch.tensor([[192.0, 96.0, 517.0, 0.0]], dtype=torch.float32)
    setting_t = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    tab_dict = {"demo": demo_t, "rates": rates_t, "intervals": intervals_t, "setting": setting_t}
    ecg_t = torch.from_numpy(fixture_waveform).unsqueeze(0)

    with torch.no_grad():
        ref_probs = torch.sigmoid(ref_net(ecg_t, tab_dict)).numpy()[0]

    # 2. Application InferenceEngine Execution
    app_result = inference_engine.predict_single(fixture_waveform, fixture_clinical)
    app_probs = np.array([app_result["probabilities"][lbl] for lbl in EXPECTED_LABELS])

    # Assert numerical parity to 1e-6 tolerance
    max_discrepancy = float(np.max(np.abs(ref_probs - app_probs)))
    assert max_discrepancy < 1e-6, f"Parity discrepancy {max_discrepancy} exceeded tolerance 1e-6."


def test_explain_ecg_saliency_structure(inference_engine, sample_patient_inputs):
    """Verify that Gradient x Input saliency produces valid attribution maps and percentiles."""
    waveform, clinical = sample_patient_inputs
    sal_result = inference_engine.explain_ecg_saliency(waveform, clinical, target_label="AS")

    assert sal_result["target_label"] == "AS"
    assert sal_result["raw_ecg"].shape == (12, 2500)
    assert sal_result["saliency"].shape == (12, 2500)
    assert isinstance(sal_result["predicted_probability"], float)
    assert 0.0 <= sal_result["predicted_probability"] <= 1.0

    # Saliency must be non-negative smoothed absolute attributions
    assert np.all(sal_result["saliency"] >= 0.0)
    assert not np.isnan(sal_result["saliency"]).any()
    assert sal_result["percentile_90"] >= 0.0
    assert sal_result["percentile_95"] >= sal_result["percentile_90"]

    # Reject invalid target
    with pytest.raises(ValueError):
        inference_engine.explain_ecg_saliency(waveform, clinical, target_label="INVALID_TARGET")
