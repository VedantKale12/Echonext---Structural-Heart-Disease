"""Unit tests for configuration and schema validation."""

import unittest
from pathlib import Path
from validation import (
    EXPECTED_LABELS,
    EXPECTED_GROUP_DIMS,
    validate_model_config,
    validate_thresholds,
    validate_all_configurations
)


class TestConfigValidation(unittest.TestCase):
    """Test suite for configuration validation logic."""

    def setUp(self):
        self.root_dir = Path(__file__).resolve().parent.parent

    def test_live_configuration_files(self):
        """Verify that existing workspace config files and checkpoints pass validation."""
        is_valid, errors = validate_all_configurations(self.root_dir)
        self.assertTrue(is_valid, f"Configuration validation failed with errors: {errors}")

    def test_missing_keys_detected(self):
        """Verify that missing required keys are caught."""
        bad_config = {
            "project": "EchoNext",
            "sampling_rate_hz": 250
        }
        errors = validate_model_config(bad_config)
        self.assertTrue(any("Missing required key" in err for err in errors))

    def test_incorrect_labels_detected(self):
        """Verify that incorrect label order or count is flagged."""
        bad_config = {
            "project": "EchoNext",
            "selected_single_model": "multimodal_cnn_full_s3",
            "single_checkpoint": "multimodal_cnn_full_s3.pt",
            "ensemble_members": [],
            "sampling_rate_hz": 250,
            "duration_seconds": 10,
            "samples_per_lead": 2500,
            "number_of_leads": 12,
            "model_ecg_input_shape": [12, 2500],
            "label_order": ["AS", "MR"],  # Too few labels
            "target_columns": {"AS": "col1", "MR": "col2"},
            "tabular_array_column_order": ["sex", "age_at_ecg", "ventricular_rate", "atrial_rate", "pr_interval", "qrs_duration", "qt_corrected"],
            "setting_order": ["inpatient", "emergency", "outpatient", "procedural"],
            "group_dimensions": EXPECTED_GROUP_DIMS,
            "feature_groups": {}
        }
        errors = validate_model_config(bad_config)
        self.assertTrue(any("Label order mismatch" in err for err in errors))

    def test_invalid_thresholds_flagged(self):
        """Verify that out-of-bound or non-numeric thresholds are flagged."""
        bad_thresholds = {
            "model_name": "multimodal_cnn_full_s3",
            "label_order": EXPECTED_LABELS,
            "thresholds": {
                "AS": 1.25,  # > 1.0 invalid
                "MR": -0.1,  # < 0.0 invalid
                "LVH": "high",  # non-numeric invalid
                "Reduced_LVEF": 0.26,
                "Pulm_HTN": 0.31,
                "Any_SHD": 0.51
            },
            "source": "validation",
            "method": "roc_maximize_tpr_minus_fpr"
        }
        errors = validate_thresholds(bad_thresholds)
        self.assertTrue(len(errors) >= 3)
        self.assertTrue(any("must be strictly between 0 and 1" in err for err in errors))
        self.assertTrue(any("must be numeric" in err for err in errors))

    def test_threshold_source_provenance_check(self):
        """Verify that non-validation derived thresholds are flagged."""
        bad_provenance = {
            "model_name": "multimodal_cnn_full_s3",
            "label_order": EXPECTED_LABELS,
            "thresholds": {lbl: 0.5 for lbl in EXPECTED_LABELS},
            "source": "test_set",  # Invalid source!
            "method": "roc_maximize_tpr_minus_fpr"
        }
        errors = validate_thresholds(bad_provenance)
        self.assertTrue(any("Thresholds source must be 'validation'" in err for err in errors))


if __name__ == "__main__":
    unittest.main()

