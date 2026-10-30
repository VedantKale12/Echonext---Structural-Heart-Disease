"""EchoNext SHD - Preprocessing Module.

Prepares 12-lead ECG waveforms and grouped tabular clinical features
according to the research pipeline specifications:
- 12 leads, 10 seconds @ 250 Hz (2,500 samples per lead)
- Waveform shape: (12, 2500) per record, batched to (1, 12, 2500)
- Tabular groups: demo (2), rates (3), intervals (4), setting (4)
- Missing value handling for atrial_rate and pr_interval
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch

EXPECTED_LEADS = 12
EXPECTED_SAMPLES = 2500
SETTINGS = ["inpatient", "emergency", "outpatient", "procedural"]

RAW_TAB_COLUMNS = [
    "sex",
    "age_at_ecg",
    "ventricular_rate",
    "atrial_rate",
    "pr_interval",
    "qrs_duration",
    "qt_corrected"
]


def prepare_ecg_tensor(
    waveform: Union[np.ndarray, torch.Tensor, List[List[float]]]
) -> torch.Tensor:
    """Validate and format 12-lead ECG waveform into a batched float32 tensor.
    
    Accepts:
        waveform: Shape (12, 2500) or (1, 12, 2500)
        
    Returns:
        torch.Tensor of shape (1, 12, 2500), dtype float32
        
    Raises:
        ValueError: If shape is incompatible, leads != 12, length != 2500,
                    or values contain NaN or Inf.
    """
    if isinstance(waveform, torch.Tensor):
        x = waveform.clone().detach()
    elif isinstance(waveform, (np.ndarray, list)):
        x = torch.from_numpy(np.asarray(waveform, dtype=np.float32))
    else:
        raise TypeError(
            f"Unsupported waveform type '{type(waveform).__name__}'. "
            f"Expected numpy.ndarray, torch.Tensor, or nested list."
        )

    # Dimensionality check
    if x.ndim == 2:
        if x.shape[0] == 2500 and x.shape[1] == 12:
            raise ValueError(
                f"ECG waveform shape is (2500, 12). Expected (12, 2500) where dimension 0 "
                f"indexes the 12 leads and dimension 1 indexes the 2500 time samples. "
                f"Please transpose input explicitly before passing."
            )
        if x.shape[0] != EXPECTED_LEADS or x.shape[1] != EXPECTED_SAMPLES:
            raise ValueError(
                f"Incompatible ECG waveform shape {tuple(x.shape)}. "
                f"Expected exactly ({EXPECTED_LEADS}, {EXPECTED_SAMPLES}) "
                f"(12 leads, 2500 samples at 250 Hz for 10 seconds)."
            )
        x = x.unsqueeze(0)
    elif x.ndim == 3:
        if x.shape[1] != EXPECTED_LEADS or x.shape[2] != EXPECTED_SAMPLES:
            raise ValueError(
                f"Incompatible batched ECG shape {tuple(x.shape)}. "
                f"Expected (B, {EXPECTED_LEADS}, {EXPECTED_SAMPLES})."
            )
    else:
        raise ValueError(
            f"Expected 2D or 3D ECG tensor, got {x.ndim}D tensor with shape {tuple(x.shape)}."
        )

    # Check for NaN / Inf
    if torch.isnan(x).any():
        raise ValueError("ECG waveform contains NaN (missing) values.")
    if torch.isinf(x).any():
        raise ValueError("ECG waveform contains infinite values.")

    return x.to(dtype=torch.float32)


def parse_sex(sex_val: Any) -> float:
    """Parse patient biological sex into float (Male=1.0, Female=0.0)."""
    if isinstance(sex_val, (int, float)):
        if sex_val in (0, 1, 0.0, 1.0):
            return float(sex_val)
    s = str(sex_val).strip().lower()
    if s in ("male", "m", "1", "1.0"):
        return 1.0
    if s in ("female", "f", "0", "0.0"):
        return 0.0
    raise ValueError(f"Unrecognized sex value '{sex_val}'. Expected 'male'/'m' or 'female'/'f'.")


def prepare_tabular_tensors(
    data: Dict[str, Any],
    batch_dim: bool = True
) -> Dict[str, torch.Tensor]:
    """Convert clinical patient dictionary into grouped feature tensors matching notebook build_tab().
    
    Required keys in data:
        - age_at_ecg: float (years)
        - sex: str or float ('male'/'female')
        - ventricular_rate: float (bpm)
        - atrial_rate: float or None (bpm; 0 or None indicates unmeasurable/missing)
        - pr_interval: float or None (ms; 0 or None indicates unmeasurable/missing)
        - qrs_duration: float (ms)
        - qt_corrected: float (ms)
        - location_setting: str ('inpatient', 'emergency', 'outpatient', 'procedural')
        
    Returns:
        Dictionary of torch.Tensor for groups:
        - 'demo': (B, 2) -> [age_at_ecg, sex]
        - 'rates': (B, 3) -> [ventricular_rate, atrial_rate, atrial_rate_missing]
        - 'intervals': (B, 4) -> [pr_interval, qrs_duration, qt_corrected, pr_interval_missing]
        - 'setting': (B, 4) -> 4-dim one-hot vector across SETTINGS
    """
    # 1. Demographics
    if "age_at_ecg" not in data or data["age_at_ecg"] is None:
        raise ValueError("Missing required clinical field 'age_at_ecg'.")
    age = float(data["age_at_ecg"])

    if "sex" not in data or data["sex"] is None:
        raise ValueError("Missing required clinical field 'sex'.")
    sex = parse_sex(data["sex"])

    # 2. Rates
    if "ventricular_rate" not in data or data["ventricular_rate"] is None:
        raise ValueError("Missing required clinical field 'ventricular_rate'.")
    vent_rate = float(data["ventricular_rate"])

    atrial_raw = data.get("atrial_rate")
    if atrial_raw is None or np.isnan(float(atrial_raw)) or float(atrial_raw) <= 0.0:
        atrial_rate = 0.0
        atrial_missing = 1.0
    else:
        atrial_rate = float(atrial_raw)
        atrial_missing = 0.0

    # 3. Intervals
    pr_raw = data.get("pr_interval")
    if pr_raw is None or np.isnan(float(pr_raw)) or float(pr_raw) <= 0.0:
        pr_interval = 0.0
        pr_missing = 1.0
    else:
        pr_interval = float(pr_raw)
        pr_missing = 0.0

    if "qrs_duration" not in data or data["qrs_duration"] is None:
        raise ValueError("Missing required clinical field 'qrs_duration'.")
    qrs_duration = float(data["qrs_duration"])

    if "qt_corrected" not in data or data["qt_corrected"] is None:
        raise ValueError("Missing required clinical field 'qt_corrected'.")
    qt_corrected = float(data["qt_corrected"])

    # 4. Location Setting
    setting_raw = str(data.get("location_setting", "")).strip().lower()
    if setting_raw not in SETTINGS:
        raise ValueError(
            f"Invalid location_setting '{setting_raw}'. Must be one of {SETTINGS}."
        )
    setting_vec = [1.0 if setting_raw == s else 0.0 for s in SETTINGS]

    # Assemble groups matching notebook build_tab()
    # demo: [age_at_ecg, sex]
    demo_arr = [age, sex]
    # rates: [ventricular_rate, atrial_rate, atrial_rate_missing]
    rates_arr = [vent_rate, atrial_rate, atrial_missing]
    # intervals: [pr_interval, qrs_duration, qt_corrected, pr_interval_missing]
    intervals_arr = [pr_interval, qrs_duration, qt_corrected, pr_missing]
    # setting: [inpatient, emergency, outpatient, procedural]
    setting_arr = setting_vec

    if batch_dim:
        return {
            "demo": torch.tensor([demo_arr], dtype=torch.float32),
            "rates": torch.tensor([rates_arr], dtype=torch.float32),
            "intervals": torch.tensor([intervals_arr], dtype=torch.float32),
            "setting": torch.tensor([setting_arr], dtype=torch.float32)
        }
    else:
        return {
            "demo": torch.tensor(demo_arr, dtype=torch.float32),
            "rates": torch.tensor(rates_arr, dtype=torch.float32),
            "intervals": torch.tensor(intervals_arr, dtype=torch.float32),
            "setting": torch.tensor(setting_arr, dtype=torch.float32)
        }

