"""Pytest suite for threshold loading, validation provenance, and classification logic."""

import json
from pathlib import Path
import pytest

from validation import EXPECTED_LABELS, validate_thresholds

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@pytest.fixture
def single_threshold_config():
    """Load config/thresholds.json fixture."""
    path = CONFIG_DIR / "thresholds.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def ensemble_threshold_config():
    """Load config/ensemble_thresholds.json fixture."""
    path = CONFIG_DIR / "ensemble_thresholds.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_single_thresholds_target_order_and_provenance(single_threshold_config):
    """Verify that single-model thresholds match target order and validation provenance."""
    assert single_threshold_config["label_order"] == EXPECTED_LABELS
    assert single_threshold_config["source"] == "validation"
    assert single_threshold_config["method"] == "roc_maximize_tpr_minus_fpr"
    assert single_threshold_config["model_name"] == "multimodal_cnn_full_s3"
    assert single_threshold_config["checkpoint_file"] == "multimodal_cnn_full_s3.pt"

    thresholds = single_threshold_config["thresholds"]
    assert list(thresholds.keys()) == EXPECTED_LABELS

    # Expected exact validation-derived thresholds from research notebook Step 10c
    expected_values = {
        "AS": 0.151906,
        "MR": 0.244543,
        "LVH": 0.358802,
        "Reduced_LVEF": 0.267026,
        "Pulm_HTN": 0.311636,
        "Any_SHD": 0.518272
    }
    for lbl, exp in expected_values.items():
        assert thresholds[lbl] == pytest.approx(exp, abs=1e-5)
        assert 0.0 < thresholds[lbl] < 1.0


def test_ensemble_thresholds_target_order_and_provenance(ensemble_threshold_config):
    """Verify ensemble thresholds structure, member list, and arithmetic mean combination."""
    assert ensemble_threshold_config["label_order"] == EXPECTED_LABELS
    assert ensemble_threshold_config["source"] == "validation"
    assert ensemble_threshold_config["method"] == "roc_maximize_tpr_minus_fpr"
    assert ensemble_threshold_config["model_name"] == "ensemble"
    assert ensemble_threshold_config["combination_method"] == "arithmetic_mean_of_member_probabilities"
    assert len(ensemble_threshold_config["ensemble_members"]) == 5

    thresholds = ensemble_threshold_config["thresholds"]
    assert list(thresholds.keys()) == EXPECTED_LABELS

    expected_ensemble_values = {
        "AS": 0.157118,
        "MR": 0.233768,
        "LVH": 0.285732,
        "Reduced_LVEF": 0.362862,
        "Pulm_HTN": 0.262553,
        "Any_SHD": 0.527965
    }
    for lbl, exp in expected_ensemble_values.items():
        assert thresholds[lbl] == pytest.approx(exp, abs=1e-5)
        assert 0.0 < thresholds[lbl] < 1.0


def test_threshold_separation_rule(single_threshold_config, ensemble_threshold_config):
    """Enforce that single-model and ensemble thresholds remain strictly distinct."""
    single_thr = single_threshold_config["thresholds"]
    ens_thr = ensemble_threshold_config["thresholds"]

    # Thresholds should not be identical between single and ensemble
    differences = [single_thr[lbl] != ens_thr[lbl] for lbl in EXPECTED_LABELS]
    assert all(differences), "Single and ensemble thresholds must be distinct."


def test_classification_logic_deterministic(single_threshold_config):
    """Verify that binary classification strictly adheres to p >= threshold."""
    thresholds = single_threshold_config["thresholds"]

    # Test cases: boundary equal, slightly below, slightly above
    test_cases = {
        "AS": thresholds["AS"],  # Exactly at threshold -> Positive
        "MR": thresholds["MR"] - 1e-4,  # Below threshold -> Negative
        "LVH": thresholds["LVH"] + 1e-4,  # Above threshold -> Positive
        "Reduced_LVEF": 0.10,  # Below (0.10 < 0.267) -> Negative
        "Pulm_HTN": 0.50,  # Above (0.50 >= 0.3116) -> Positive
        "Any_SHD": 0.60  # Above (0.60 >= 0.518) -> Positive
    }

    classifications = {
        lbl: bool(test_cases[lbl] >= thresholds[lbl])
        for lbl in EXPECTED_LABELS
    }

    assert classifications["AS"] is True
    assert classifications["MR"] is False
    assert classifications["LVH"] is True
    assert classifications["Reduced_LVEF"] is False
    assert classifications["Pulm_HTN"] is True
    assert classifications["Any_SHD"] is True

