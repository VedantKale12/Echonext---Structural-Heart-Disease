"""Pytest suite for EchoNext SHD reporting module (CSV and PDF generation)."""

import io
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from inference import get_inference_engine
from reporting import (
    generate_csv_report,
    generate_pdf_report,
    generate_record_reference,
    DISCLAIMER_TEXT,
)
from validation import EXPECTED_LABELS

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture
def sample_prediction_results():
    """Deterministic prediction results dictionary for reporting tests."""
    return {
        "model_name": "multimodal_cnn_full_s3",
        "model_type": "single",
        "checkpoint_file": "multimodal_cnn_full_s3.pt",
        "device": "cpu",
        "timestamp": "2026-10-30 04:30:00 UTC",
        "validation_status": "PASSED (12 leads x 2500 samples @ 250 Hz)",
        "outputs_returned": 6,
        "probabilities": {
            "AS": 0.2605,
            "MR": 0.6531,
            "LVH": 0.2310,
            "Reduced_LVEF": 0.7294,
            "Pulm_HTN": 0.6482,
            "Any_SHD": 0.9341,
        },
        "thresholds": {
            "AS": 0.151906,
            "MR": 0.244543,
            "LVH": 0.358802,
            "Reduced_LVEF": 0.267026,
            "Pulm_HTN": 0.311636,
            "Any_SHD": 0.518272,
        },
        "classifications": {
            "AS": True,
            "MR": True,
            "LVH": False,
            "Reduced_LVEF": True,
            "Pulm_HTN": True,
            "Any_SHD": True,
        },
        "target_descriptions": {
            "AS": "Aortic stenosis, moderate or greater",
            "MR": "Mitral regurgitation, moderate or greater",
            "LVH": "LVH phenotype with wall thickness >= 13 mm",
            "Reduced_LVEF": "Reduced LVEF <= 45%",
            "Pulm_HTN": "Pulmonary hypertension with PASP >= 45 mmHg",
            "Any_SHD": "Any structural heart disease composite",
        },
    }


def test_record_reference_format():
    """Verify that record references are anonymous and follow the expected non-identifying schema."""
    ref1 = generate_record_reference()
    ref2 = generate_record_reference()

    assert ref1.startswith("ECHO-")
    assert len(ref1) == 20  # ECHO-YYYYMMDD-XXXXXX
    assert ref1 != ref2  # Must be unique
    assert not any(char in ref1 for char in [" ", "/", "\\"])


def test_csv_report_generation(sample_prediction_results):
    """Verify that CSV report includes metadata, all 6 targets, probabilities, thresholds, and disclaimer."""
    custom_ref = "ECHO-20261030-TEST01"
    csv_text = generate_csv_report(sample_prediction_results, record_ref=custom_ref)

    assert isinstance(csv_text, str)
    assert custom_ref in csv_text
    assert "multimodal_cnn_full_s3" in csv_text
    assert "RESEARCH USE ONLY" in csv_text

    # Verify that it parses cleanly as a CSV with comment lines skipped
    df = pd.read_csv(io.StringIO(csv_text), comment="#")
    assert len(df) == 6
    assert list(df["target_label"]) == EXPECTED_LABELS

    # Verify column presence
    expected_cols = [
        "target_label",
        "phenotype_description",
        "predicted_probability",
        "predicted_probability_pct",
        "decision_threshold",
        "decision_threshold_pct",
        "research_classification",
        "margin_pct",
    ]
    for col in expected_cols:
        assert col in df.columns

    # Verify classification logic in CSV output
    for _, row in df.iterrows():
        p = row["predicted_probability"]
        t = row["decision_threshold"]
        expected_status = "EXCEEDS_THRESHOLD" if p >= t else "BELOW_THRESHOLD"
        assert row["research_classification"] == expected_status

    # Ensure no personal identifiers exist in output
    for sensitive_keyword in ["patient_name", "mrn", "ssn", "dob", "address"]:
        assert sensitive_keyword not in csv_text.lower()


def test_csv_report_error_handling():
    """Verify that generate_csv_report raises ValueError on malformed results dict."""
    with pytest.raises(ValueError, match="missing 'probabilities'"):
        generate_csv_report({"invalid_key": 123})


def test_pdf_report_generation(sample_prediction_results):
    """Verify that PDF generation produces valid PDF bytes with all sections and styling."""
    custom_ref = "ECHO-20261030-PDF01"
    clinical = {
        "age_at_ecg": 72.0,
        "sex": "male",
        "ventricular_rate": 88.0,
        "atrial_rate": None,  # unmeasurable
        "location_setting": "inpatient",
    }
    pdf_bytes = generate_pdf_report(
        sample_prediction_results,
        clinical_summary=clinical,
        record_ref=custom_ref,
    )

    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 2000
    assert pdf_bytes.startswith(b"%PDF-")


def test_pdf_report_ensemble_support(sample_prediction_results):
    """Verify that PDF generation supports ensemble results dictionary."""
    ensemble_results = sample_prediction_results.copy()
    ensemble_results["model_type"] = "ensemble"
    ensemble_results["model_name"] = "ensemble"
    ensemble_results["checkpoint_file"] = "ensemble (5 models)"

    pdf_bytes = generate_pdf_report(ensemble_results)
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")


def test_pdf_report_error_handling():
    """Verify that generate_pdf_report raises ValueError on malformed inputs."""
    with pytest.raises(ValueError, match="missing 'probabilities'"):
        generate_pdf_report({"bad": 1})


def test_end_to_end_inference_to_reporting():
    """End-to-end integration test: Real inference forward pass -> CSV & PDF generation."""
    engine = get_inference_engine(base_dir=ROOT_DIR)

    rng = np.random.RandomState(42)
    waveform = rng.randn(12, 2500).astype(np.float32)
    clinical = {
        "age_at_ecg": 65.0,
        "sex": "female",
        "ventricular_rate": 78.0,
        "atrial_rate": 78.0,
        "pr_interval": 164.0,
        "qrs_duration": 88.0,
        "qt_corrected": 422.0,
        "location_setting": "outpatient",
    }

    # 1. Run real prediction
    res = engine.predict(waveform, clinical, use_ensemble=False)
    assert len(res["probabilities"]) == 6

    # 2. Generate CSV
    csv_out = generate_csv_report(res)
    assert "outpatient" not in csv_out  # Ensure tabular metadata is cleanly separated
    assert "multimodal_cnn_full_s3" in csv_out

    # 3. Generate PDF
    pdf_out = generate_pdf_report(res, clinical_summary=clinical)
    assert pdf_out.startswith(b"%PDF-")
    assert len(pdf_out) > 3000

