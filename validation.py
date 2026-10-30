"""EchoNext SHD - Validation Module.

Provides configuration validation, input data schema checking,
and bounds verification for ECG and tabular clinical features.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_LABELS = [
    "AS",
    "MR",
    "LVH",
    "Reduced_LVEF",
    "Pulm_HTN",
    "Any_SHD"
]

EXPECTED_TARGET_NAMES = {
    "AS": "Aortic stenosis, moderate or greater",
    "MR": "Mitral regurgitation, moderate or greater",
    "LVH": "LVH phenotype with wall thickness ≥13 mm",
    "Reduced_LVEF": "Reduced LVEF ≤45%",
    "Pulm_HTN": "Pulmonary hypertension with PASP ≥45 mmHg",
    "Any_SHD": "Any structural heart disease composite"
}

EXPECTED_GROUP_DIMS = {
    "demo": 2,
    "rates": 3,
    "intervals": 4,
    "setting": 4
}

EXPECTED_SETTINGS = [
    "inpatient",
    "emergency",
    "outpatient",
    "procedural"
]

EXPECTED_TABULAR_ARRAY_COLS = [
    "sex",
    "age_at_ecg",
    "ventricular_rate",
    "atrial_rate",
    "pr_interval",
    "qrs_duration",
    "qt_corrected"
]

# Clinical plausibility bounds for validation
FEATURE_RANGES = {
    "age_at_ecg": (0.0, 120.0),
    "ventricular_rate": (20.0, 300.0),
    "atrial_rate": (0.0, 300.0),      # 0 indicates unmeasurable / missing
    "pr_interval": (0.0, 500.0),       # 0 indicates unmeasurable / missing
    "qrs_duration": (30.0, 300.0),
    "qt_corrected": (200.0, 700.0)
}


class ConfigValidationError(Exception):
    """Raised when configuration validation fails."""
    pass


def load_json_file(file_path: Path) -> Dict[str, Any]:
    """Load and parse a JSON configuration file."""
    if not file_path.exists():
        raise ConfigValidationError(f"Configuration file not found: {file_path}")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ConfigValidationError(f"Malformed JSON in {file_path}: {e}") from e


def validate_model_config(
    config: Dict[str, Any],
    checkpoints_dir: Optional[Path] = None
) -> List[str]:
    """Validate model_config.json structure, dimensions, and checkpoint compatibility.
    
    Returns a list of error messages (empty if valid).
    """
    errors: List[str] = []

    required_keys = [
        "project",
        "selected_single_model",
        "single_checkpoint",
        "ensemble_members",
        "sampling_rate_hz",
        "duration_seconds",
        "samples_per_lead",
        "number_of_leads",
        "model_ecg_input_shape",
        "label_order",
        "target_columns",
        "tabular_array_column_order",
        "setting_order",
        "group_dimensions",
        "feature_groups"
    ]
    for key in required_keys:
        if key not in config:
            errors.append(f"Missing required key in model_config: '{key}'")

    # ECG specs
    if config.get("sampling_rate_hz") != 250:
        errors.append(f"Expected sampling_rate_hz=250, got {config.get('sampling_rate_hz')}")
    if config.get("duration_seconds") != 10:
        errors.append(f"Expected duration_seconds=10, got {config.get('duration_seconds')}")
    if config.get("samples_per_lead") != 2500:
        errors.append(f"Expected samples_per_lead=2500, got {config.get('samples_per_lead')}")
    if config.get("number_of_leads") != 12:
        errors.append(f"Expected number_of_leads=12, got {config.get('number_of_leads')}")
    if config.get("model_ecg_input_shape") != [12, 2500]:
        errors.append(f"Expected model_ecg_input_shape=[12, 2500], got {config.get('model_ecg_input_shape')}")

    # Labels
    labels = config.get("label_order", [])
    if labels != EXPECTED_LABELS:
        errors.append(f"Label order mismatch. Expected {EXPECTED_LABELS}, got {labels}")

    # Target column mapping
    target_cols = config.get("target_columns", {})
    if len(target_cols) != len(EXPECTED_LABELS):
        errors.append(f"target_columns must have {len(EXPECTED_LABELS)} entries, got {len(target_cols)}")
    for lbl in EXPECTED_LABELS:
        if lbl not in target_cols:
            errors.append(f"target_columns missing target '{lbl}'")

    # Tabular column ordering
    tab_cols = config.get("tabular_array_column_order", [])
    if tab_cols != EXPECTED_TABULAR_ARRAY_COLS:
        errors.append(f"Tabular column order mismatch. Expected {EXPECTED_TABULAR_ARRAY_COLS}, got {tab_cols}")

    # Setting order
    setting_order = config.get("setting_order", [])
    if setting_order != EXPECTED_SETTINGS:
        errors.append(f"Setting order mismatch. Expected {EXPECTED_SETTINGS}, got {setting_order}")

    # Group dimensions
    group_dims = config.get("group_dimensions", {})
    if group_dims != EXPECTED_GROUP_DIMS:
        errors.append(f"Group dimensions mismatch. Expected {EXPECTED_GROUP_DIMS}, got {group_dims}")

    # Checkpoint existence
    if checkpoints_dir and checkpoints_dir.exists():
        single_ckpt = config.get("single_checkpoint")
        if single_ckpt:
            ckpt_path = checkpoints_dir / single_ckpt
            if not ckpt_path.exists():
                errors.append(f"Single checkpoint file not found: {ckpt_path}")
            elif ckpt_path.stat().st_size == 0:
                errors.append(f"Single checkpoint file is empty (0 bytes): {ckpt_path}")

        members = config.get("ensemble_members", [])
        for m in members:
            member_ckpt = checkpoints_dir / f"{m}.pt"
            if not member_ckpt.exists():
                errors.append(f"Ensemble member checkpoint not found: {member_ckpt}")
            elif member_ckpt.stat().st_size == 0:
                errors.append(f"Ensemble member checkpoint is empty: {member_ckpt}")

    return errors


def validate_thresholds(
    threshold_data: Dict[str, Any],
    expected_model_name: Optional[str] = None,
    is_ensemble: bool = False
) -> List[str]:
    """Validate thresholds.json or ensemble_thresholds.json.
    
    Verifies keys, probability bounds (0, 1), and provenance metadata.
    """
    errors: List[str] = []

    required_keys = ["model_name", "label_order", "thresholds", "source", "method"]
    if is_ensemble:
        required_keys.extend(["ensemble_members", "combination_method"])

    for key in required_keys:
        if key not in threshold_data:
            errors.append(f"Threshold config missing key: '{key}'")

    if expected_model_name and threshold_data.get("model_name") != expected_model_name:
        errors.append(
            f"model_name mismatch in thresholds: expected '{expected_model_name}', "
            f"got '{threshold_data.get('model_name')}'"
        )

    labels = threshold_data.get("label_order", [])
    if labels != EXPECTED_LABELS:
        errors.append(f"Thresholds label_order mismatch. Expected {EXPECTED_LABELS}, got {labels}")

    thresholds = threshold_data.get("thresholds", {})
    if len(thresholds) != len(EXPECTED_LABELS):
        errors.append(f"Thresholds count must be {len(EXPECTED_LABELS)}, got {len(thresholds)}")

    for lbl in EXPECTED_LABELS:
        if lbl not in thresholds:
            errors.append(f"Missing threshold for label '{lbl}'")
        else:
            val = thresholds[lbl]
            if not isinstance(val, (int, float)):
                errors.append(f"Threshold for '{lbl}' must be numeric, got {type(val).__name__}")
            elif not (0.0 < val < 1.0):
                errors.append(f"Threshold for '{lbl}' must be strictly between 0 and 1, got {val}")

    if threshold_data.get("source") != "validation":
        errors.append(
            f"Thresholds source must be 'validation' (provenance check failed), "
            f"got '{threshold_data.get('source')}'"
        )

    return errors


def validate_ecg_input(waveform: Any) -> Tuple[bool, List[str]]:
    """Validate raw ECG waveform before preprocessing.
    
    Checks dimension, lead count, sample length, and finiteness.
    """
    errors: List[str] = []
    try:
        import numpy as np
        arr = np.asarray(waveform)
        if arr.ndim == 2:
            if arr.shape[0] == 2500 and arr.shape[1] == 12:
                errors.append(
                    "Waveform has shape (2500, 12). Expected (12, 2500) with leads along axis 0."
                )
            elif arr.shape[0] != 12 or arr.shape[1] != 2500:
                errors.append(
                    f"Waveform shape is {arr.shape}. Expected (12, 2500) (12 leads, 2500 samples)."
                )
        elif arr.ndim == 3:
            if arr.shape[1] != 12 or arr.shape[2] != 2500:
                errors.append(
                    f"Batched waveform shape is {arr.shape}. Expected (B, 12, 2500)."
                )
        else:
            errors.append(f"Expected 2D or 3D waveform array, got {arr.ndim}D array.")

        if np.isnan(arr).any():
            errors.append("Waveform contains NaN (missing) signal values.")
        if np.isinf(arr).any():
            errors.append("Waveform contains Infinite signal values.")
    except Exception as e:
        errors.append(f"Failed to inspect waveform: {e}")

    return len(errors) == 0, errors


def validate_clinical_input(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate clinical patient parameters and plausible medical ranges.
    
    Checks presence of mandatory fields and clinical plausibility bounds.
    """
    errors: List[str] = []

    # Required fields
    required = ["age_at_ecg", "sex", "ventricular_rate", "qrs_duration", "qt_corrected", "location_setting"]
    for field in required:
        if field not in data or data[field] is None:
            errors.append(f"Missing required clinical field: '{field}'")

    # Range checks
    for field, (low, high) in FEATURE_RANGES.items():
        if field in data and data[field] is not None:
            try:
                val = float(data[field])
                if not (low <= val <= high):
                    errors.append(
                        f"Field '{field}' value {val} is outside clinical plausibility range [{low}, {high}]."
                    )
            except (ValueError, TypeError):
                errors.append(f"Field '{field}' must be a valid numeric value.")

    # Setting check
    if "location_setting" in data and data["location_setting"] is not None:
        setting = str(data["location_setting"]).strip().lower()
        if setting not in EXPECTED_SETTINGS:
            errors.append(
                f"Invalid location_setting '{setting}'. Must be one of {EXPECTED_SETTINGS}."
            )

    return len(errors) == 0, errors


def validate_all_configurations(
    base_dir: Path
) -> Tuple[bool, Dict[str, List[str]]]:
    """Perform end-to-end configuration and checkpoint validation.
    
    Returns (is_valid, error_dict).
    """
    config_dir = base_dir / "config"
    checkpoints_dir = base_dir / "checkpoints"

    all_errors: Dict[str, List[str]] = {}

    # 1. model_config.json
    try:
        model_cfg = load_json_file(config_dir / "model_config.json")
        cfg_errors = validate_model_config(model_cfg, checkpoints_dir)
        if cfg_errors:
            all_errors["model_config.json"] = cfg_errors
    except ConfigValidationError as e:
        all_errors["model_config.json"] = [str(e)]
        model_cfg = None

    # 2. thresholds.json
    try:
        single_thr = load_json_file(config_dir / "thresholds.json")
        expected_model = model_cfg.get("selected_single_model") if model_cfg else None
        thr_errors = validate_thresholds(single_thr, expected_model_name=expected_model, is_ensemble=False)
        if thr_errors:
            all_errors["thresholds.json"] = thr_errors
    except ConfigValidationError as e:
        all_errors["thresholds.json"] = [str(e)]

    # 3. ensemble_thresholds.json
    try:
        ens_thr = load_json_file(config_dir / "ensemble_thresholds.json")
        ens_errors = validate_thresholds(ens_thr, expected_model_name="ensemble", is_ensemble=True)
        if ens_errors:
            all_errors["ensemble_thresholds.json"] = ens_errors
    except ConfigValidationError as e:
        all_errors["ensemble_thresholds.json"] = [str(e)]

    is_valid = len(all_errors) == 0
    return is_valid, all_errors


if __name__ == "__main__":
    # Test on current workspace
    root_path = Path(__file__).resolve().parent
    valid, report = validate_all_configurations(root_path)
    if valid:
        print("ALL CONFIGURATIONS AND CHECKPOINTS VALIDATED SUCCESSFULLY!")
    else:
        print("CONFIGURATION VALIDATION ERRORS FOUND:")
        for file, errs in report.items():
            print(f"\n[{file}]")
            for err in errs:
                print(f"  - {err}")

