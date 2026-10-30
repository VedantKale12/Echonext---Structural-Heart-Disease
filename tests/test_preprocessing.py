"""Unit tests for ECG waveform and tabular preprocessing."""

import unittest
import numpy as np
import torch

from preprocessing import (
    prepare_ecg_tensor,
    prepare_tabular_tensors,
    parse_sex,
    EXPECTED_LEADS,
    EXPECTED_SAMPLES,
    SETTINGS
)


class TestPreprocessing(unittest.TestCase):
    """Test suite for preprocessing pipelines."""

    def setUp(self):
        self.valid_waveform_2d = np.random.randn(EXPECTED_LEADS, EXPECTED_SAMPLES).astype(np.float32)
        self.valid_waveform_3d = np.random.randn(1, EXPECTED_LEADS, EXPECTED_SAMPLES).astype(np.float32)
        self.valid_clinical_data = {
            "age_at_ecg": 62.0,
            "sex": "male",
            "ventricular_rate": 72.0,
            "atrial_rate": 72.0,
            "pr_interval": 164.0,
            "qrs_duration": 90.0,
            "qt_corrected": 430.0,
            "location_setting": "outpatient"
        }

    def test_ecg_valid_shapes(self):
        """Verify that (12, 2500) and (1, 12, 2500) produce (1, 12, 2500) float32 tensors."""
        t2d = prepare_ecg_tensor(self.valid_waveform_2d)
        self.assertEqual(t2d.shape, (1, 12, 2500))
        self.assertEqual(t2d.dtype, torch.float32)

        t3d = prepare_ecg_tensor(self.valid_waveform_3d)
        self.assertEqual(t3d.shape, (1, 12, 2500))
        self.assertEqual(t3d.dtype, torch.float32)

    def test_ecg_rejects_transposed_2500x12(self):
        """Verify that transposed input (2500, 12) is rejected instead of silently reshaped."""
        transposed = np.random.randn(2500, 12).astype(np.float32)
        with self.assertRaises(ValueError) as ctx:
            prepare_ecg_tensor(transposed)
        self.assertIn("Expected (12, 2500)", str(ctx.exception))

    def test_ecg_rejects_wrong_lead_or_sample_count(self):
        """Verify that wrong lead count or sample count is rejected."""
        # 8 leads instead of 12
        with self.assertRaises(ValueError):
            prepare_ecg_tensor(np.random.randn(8, 2500))

        # 1000 samples instead of 2500
        with self.assertRaises(ValueError):
            prepare_ecg_tensor(np.random.randn(12, 1000))

    def test_ecg_rejects_nan_and_inf(self):
        """Verify that NaNs and Infs are detected and rejected."""
        nan_wave = self.valid_waveform_2d.copy()
        nan_wave[0, 10] = np.nan
        with self.assertRaises(ValueError):
            prepare_ecg_tensor(nan_wave)

        inf_wave = self.valid_waveform_2d.copy()
        inf_wave[3, 50] = np.inf
        with self.assertRaises(ValueError):
            prepare_ecg_tensor(inf_wave)

    def test_tabular_complete_record(self):
        """Verify tabular group dimensions and exact feature alignment."""
        tabs = prepare_tabular_tensors(self.valid_clinical_data, batch_dim=True)
        self.assertIn("demo", tabs)
        self.assertIn("rates", tabs)
        self.assertIn("intervals", tabs)
        self.assertIn("setting", tabs)

        # Check shapes
        self.assertEqual(tabs["demo"].shape, (1, 2))
        self.assertEqual(tabs["rates"].shape, (1, 3))
        self.assertEqual(tabs["intervals"].shape, (1, 4))
        self.assertEqual(tabs["setting"].shape, (1, 4))

        # Check values
        # demo: [age, sex]
        self.assertAlmostEqual(tabs["demo"][0, 0].item(), 62.0)
        self.assertAlmostEqual(tabs["demo"][0, 1].item(), 1.0)  # male = 1.0

        # rates: [vent_rate, atrial_rate, missing_flag]
        self.assertAlmostEqual(tabs["rates"][0, 0].item(), 72.0)
        self.assertAlmostEqual(tabs["rates"][0, 1].item(), 72.0)
        self.assertAlmostEqual(tabs["rates"][0, 2].item(), 0.0)  # not missing

        # intervals: [pr, qrs, qtc, missing_flag]
        self.assertAlmostEqual(tabs["intervals"][0, 0].item(), 164.0)
        self.assertAlmostEqual(tabs["intervals"][0, 1].item(), 90.0)
        self.assertAlmostEqual(tabs["intervals"][0, 2].item(), 430.0)
        self.assertAlmostEqual(tabs["intervals"][0, 3].item(), 0.0)  # not missing

        # setting: outpatient index is 2
        setting_expected = [0.0, 0.0, 1.0, 0.0]
        self.assertEqual(tabs["setting"][0].tolist(), setting_expected)

    def test_tabular_missing_value_handling(self):
        """Verify that missing atrial rate and PR interval set value to 0 and flag to 1."""
        data = self.valid_clinical_data.copy()
        data["atrial_rate"] = None
        data["pr_interval"] = 0.0  # 0 indicates unmeasurable

        tabs = prepare_tabular_tensors(data, batch_dim=True)
        # rates: [vent, 0.0, 1.0]
        self.assertAlmostEqual(tabs["rates"][0, 1].item(), 0.0)
        self.assertAlmostEqual(tabs["rates"][0, 2].item(), 1.0)

        # intervals: [0.0, qrs, qtc, 1.0]
        self.assertAlmostEqual(tabs["intervals"][0, 0].item(), 0.0)
        self.assertAlmostEqual(tabs["intervals"][0, 3].item(), 1.0)

    def test_tabular_rejects_missing_mandatory_fields(self):
        """Verify that missing mandatory clinical fields raise ValueError."""
        # Missing age
        no_age = self.valid_clinical_data.copy()
        del no_age["age_at_ecg"]
        with self.assertRaises(ValueError):
            prepare_tabular_tensors(no_age)

        # Invalid setting
        bad_setting = self.valid_clinical_data.copy()
        bad_setting["location_setting"] = "home"
        with self.assertRaises(ValueError):
            prepare_tabular_tensors(bad_setting)

    def test_parse_sex(self):
        """Verify sex encoding for various string and numeric formats."""
        self.assertEqual(parse_sex("male"), 1.0)
        self.assertEqual(parse_sex("M"), 1.0)
        self.assertEqual(parse_sex(1), 1.0)
        self.assertEqual(parse_sex("female"), 0.0)
        self.assertEqual(parse_sex("F"), 0.0)
        self.assertEqual(parse_sex(0), 0.0)
        with self.assertRaises(ValueError):
            parse_sex("unknown")


if __name__ == "__main__":
    unittest.main()

