"""EchoNext SHD - Inference Engine Module.

Implements standalone, production-ready inference for trained EchoNext PyTorch checkpoints.
Supports:
- Single model inference (multimodal_cnn_full_s3) using config/thresholds.json
- Ensemble inference (5-model arithmetic mean) using config/ensemble_thresholds.json
- Lazy model loading & caching (load once, reuse for multiple inferences)
- Automatic device selection (CUDA GPU if available, otherwise CPU)
- Strict validation, finite probability checks, and structured classification results
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch

from models import HeartNet, build_model, EXPERIMENT_SPECS
from preprocessing import prepare_ecg_tensor, prepare_tabular_tensors
from validation import (
    EXPECTED_LABELS,
    EXPECTED_TARGET_NAMES,
    validate_all_configurations
)

DEFAULT_BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_DIR = DEFAULT_BASE_DIR / "config"
DEFAULT_CHECKPOINTS_DIR = DEFAULT_BASE_DIR / "checkpoints"


class ModelLoadError(Exception):
    """Raised when loading model architecture or checkpoint state dict fails."""
    pass


class InferenceError(Exception):
    """Raised when an inference forward pass fails or produces invalid outputs."""
    pass


class ModelManager:
    """Caches and manages loaded PyTorch models for fast repeated inference."""

    def __init__(
        self,
        checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
        device: Optional[torch.device] = None
    ):
        self.checkpoints_dir = checkpoints_dir
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        self._models: Dict[str, HeartNet] = {}

    def get_model(self, model_name: str) -> HeartNet:
        """Retrieve model from cache or load state dict from checkpoints."""
        if model_name in self._models:
            return self._models[model_name]

        if model_name not in EXPERIMENT_SPECS:
            raise ModelLoadError(
                f"Unknown model name '{model_name}'. Supported models: {list(EXPERIMENT_SPECS.keys())}"
            )

        spec = EXPERIMENT_SPECS[model_name]
        ckpt_path = self.checkpoints_dir / f"{model_name}.pt"
        if not ckpt_path.exists():
            raise ModelLoadError(f"Checkpoint file not found: {ckpt_path}")

        try:
            model = build_model(spec, d=128, n_out=len(EXPECTED_LABELS), mod_drop=0.0)
            state_dict = torch.load(ckpt_path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            self._models[model_name] = model
            return model
        except Exception as e:
            raise ModelLoadError(
                f"Failed to load checkpoint '{ckpt_path}' into {model_name}: {e}"
            ) from e

    def clear_cache(self) -> None:
        """Clear cached models from memory."""
        self._models.clear()


class InferenceEngine:
    """Executes single-model and ensemble inference with threshold-based classifications."""

    def __init__(
        self,
        base_dir: Path = DEFAULT_BASE_DIR,
        device: Optional[torch.device] = None
    ):
        self.base_dir = base_dir
        self.config_dir = base_dir / "config"
        self.checkpoints_dir = base_dir / "checkpoints"

        # Validate configuration files and checkpoint presence
        is_valid, errors = validate_all_configurations(self.base_dir)
        if not is_valid:
            error_msg = "; ".join(f"{k}: {v}" for k, v in errors.items())
            raise ValueError(f"Configuration validation failed: {error_msg}")

        # Load configurations
        with open(self.config_dir / "model_config.json", "r", encoding="utf-8") as f:
            self.model_config = json.load(f)
        with open(self.config_dir / "thresholds.json", "r", encoding="utf-8") as f:
            self.single_thresholds_data = json.load(f)
        with open(self.config_dir / "ensemble_thresholds.json", "r", encoding="utf-8") as f:
            self.ensemble_thresholds_data = json.load(f)

        self.selected_single_model = self.model_config["selected_single_model"]
        self.ensemble_members = self.model_config["ensemble_members"]
        self.label_order = self.model_config["label_order"]

        # Initialize Model Manager (handles lazy loading and caching)
        self.model_manager = ModelManager(self.checkpoints_dir, device=device)
        self.device = self.model_manager.device

    @torch.no_grad()
    def predict_single(
        self,
        ecg_waveform: Union[np.ndarray, torch.Tensor, List[List[float]]],
        clinical_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run inference using the selected single model (multimodal_cnn_full_s3).
        
        Args:
            ecg_waveform: Shape (12, 2500) or (1, 12, 2500)
            clinical_data: Dictionary of clinical features (age, sex, rates, intervals, setting)
            
        Returns:
            Structured prediction dictionary containing:
            - 'model_type': 'single'
            - 'model_name': model identifier
            - 'probabilities': Dict[label, float]
            - 'thresholds': Dict[label, float]
            - 'classifications': Dict[label, bool]
            - 'target_descriptions': Dict[label, str]
            - 'device': execution device (cpu / cuda)
        """
        # Preprocess and validate inputs
        ecg_tensor = prepare_ecg_tensor(ecg_waveform).to(self.device)
        tab_tensors = {
            k: v.to(self.device)
            for k, v in prepare_tabular_tensors(clinical_data, batch_dim=True).items()
        }

        # Retrieve cached model
        model = self.model_manager.get_model(self.selected_single_model)
        model.eval()

        # Forward pass with no gradients
        logits = model(ecg_tensor, tab_tensors)
        probs = torch.sigmoid(logits.float())[0].cpu().numpy()

        if np.isnan(probs).any() or np.isinf(probs).any():
            raise InferenceError("Model generated NaN or Infinite predicted probabilities.")

        # Match with single-model validation thresholds
        thresholds = self.single_thresholds_data["thresholds"]
        prob_dict = {
            lbl: float(probs[i]) for i, lbl in enumerate(self.label_order)
        }
        class_dict = {
            lbl: bool(prob_dict[lbl] >= thresholds[lbl]) for lbl in self.label_order
        }

        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        return {
            "model_type": "single",
            "model_name": self.selected_single_model,
            "checkpoint_file": f"{self.selected_single_model}.pt",
            "timestamp": now_utc,
            "validation_status": "PASSED (12 leads × 2,500 samples @ 250 Hz, valid clinical inputs)",
            "outputs_returned": len(self.label_order),
            "probabilities": prob_dict,
            "thresholds": thresholds,
            "classifications": class_dict,
            "target_descriptions": EXPECTED_TARGET_NAMES,
            "device": str(self.device),
            "disclaimer": "Research targets for structural heart disease detection, not confirmed clinical diagnoses."
        }

    @torch.no_grad()
    def predict_ensemble(
        self,
        ecg_waveform: Union[np.ndarray, torch.Tensor, List[List[float]]],
        clinical_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run inference across the 5 ensemble models and average predicted probabilities.
        
        Args:
            ecg_waveform: Shape (12, 2500) or (1, 12, 2500)
            clinical_data: Dictionary of clinical features
            
        Returns:
            Structured prediction dictionary using ensemble_thresholds.json.
        """
        # Preprocess inputs
        ecg_tensor = prepare_ecg_tensor(ecg_waveform).to(self.device)
        tab_tensors = {
            k: v.to(self.device)
            for k, v in prepare_tabular_tensors(clinical_data, batch_dim=True).items()
        }

        member_probs = []
        for m_name in self.ensemble_members:
            model = self.model_manager.get_model(m_name)
            model.eval()
            logits = model(ecg_tensor, tab_tensors)
            p = torch.sigmoid(logits.float())[0].cpu().numpy()
            member_probs.append(p)

        # Compute arithmetic mean across member probabilities
        avg_probs = np.mean(member_probs, axis=0)

        if np.isnan(avg_probs).any() or np.isinf(avg_probs).any():
            raise InferenceError("Ensemble generated NaN or Infinite predicted probabilities.")

        # Match with ensemble validation thresholds
        thresholds = self.ensemble_thresholds_data["thresholds"]
        prob_dict = {
            lbl: float(avg_probs[i]) for i, lbl in enumerate(self.label_order)
        }
        class_dict = {
            lbl: bool(prob_dict[lbl] >= thresholds[lbl]) for lbl in self.label_order
        }

        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        return {
            "model_type": "ensemble",
            "model_name": "ensemble",
            "ensemble_members": self.ensemble_members,
            "timestamp": now_utc,
            "validation_status": "PASSED (12 leads × 2,500 samples @ 250 Hz, valid clinical inputs)",
            "outputs_returned": len(self.label_order),
            "probabilities": prob_dict,
            "thresholds": thresholds,
            "classifications": class_dict,
            "target_descriptions": EXPECTED_TARGET_NAMES,
            "device": str(self.device),
            "combination_method": "arithmetic_mean_of_member_probabilities",
            "disclaimer": "Research targets for structural heart disease detection, not confirmed clinical diagnoses."
        }

    def predict(
        self,
        ecg_waveform: Union[np.ndarray, torch.Tensor, List[List[float]]],
        clinical_data: Dict[str, Any],
        use_ensemble: bool = False
    ) -> Dict[str, Any]:
        """Unified inference entry point selecting single-model or ensemble execution."""
        if use_ensemble:
            return self.predict_ensemble(ecg_waveform, clinical_data)
        return self.predict_single(ecg_waveform, clinical_data)

    def explain_ecg_saliency(
        self,
        ecg_waveform: Union[np.ndarray, torch.Tensor, List[List[float]]],
        clinical_data: Dict[str, Any],
        target_label: str = "AS",
        model_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """Compute Gradient x Input saliency attribution for an ECG waveform.
        
        Reproduces Step 12 of the original research notebook:
        Gradient x input saliency indicates which parts of each lead influenced
        the unconstrained model logit for the selected target.
        
        Args:
            ecg_waveform: Shape (12, 2500) or (1, 12, 2500)
            clinical_data: Dictionary of clinical features
            target_label: Target label to explain (must be in self.label_order)
            model_name: Checkpoint name (defaults to self.selected_single_model)
            
        Returns:
            Dict containing raw_ecg, saliency map (12, 2500), percentile thresholds,
            predicted probability, target metadata, and research disclaimer.
        """
        if target_label not in self.label_order:
            raise ValueError(
                f"Unknown target '{target_label}'. Must be one of: {self.label_order}"
            )

        name = model_name or self.selected_single_model
        model = self.model_manager.get_model(name)
        model.eval()
        model.zero_grad()

        # Prepare ECG tensor with gradient tracking enabled
        ecg_tensor = prepare_ecg_tensor(ecg_waveform).to(self.device)
        ecg_tensor = ecg_tensor.clone().detach().requires_grad_(True)

        tab_tensors = {
            k: v.to(self.device)
            for k, v in prepare_tabular_tensors(clinical_data, batch_dim=True).items()
        }

        # Forward pass
        logits = model(ecg_tensor, tab_tensors)
        target_idx = self.label_order.index(target_label)
        logit_target = logits[0, target_idx]
        pred_prob = float(torch.sigmoid(logit_target).item())

        # Backpropagation to compute gradient w.r.t. input waveform
        logit_target.backward()

        if ecg_tensor.grad is None:
            raise InferenceError("Failed to calculate gradients for waveform attribution.")

        # Gradient x Input saliency: |grad * input|
        sal = (ecg_tensor.grad * ecg_tensor.detach()).abs()[0].cpu().numpy()

        # 25-point boxcar moving average filter (100 ms at 250 Hz) matching Step 12
        k = np.ones(25) / 25.0
        sal_smooth = np.stack([np.convolve(s, k, mode="same") for s in sal])

        raw_waveform = ecg_tensor[0].detach().cpu().numpy()

        return {
            "target_label": target_label,
            "target_description": EXPECTED_TARGET_NAMES.get(target_label, target_label),
            "predicted_probability": pred_prob,
            "model_name": name,
            "raw_ecg": raw_waveform,
            "saliency": sal_smooth,
            "percentile_90": float(np.percentile(sal_smooth, 90)),
            "percentile_95": float(np.percentile(sal_smooth, 95)),
            "sampling_rate": 250,
            "total_samples": 2500,
            "duration_seconds": 10.0,
            "disclaimer": (
                "Gradient x Input saliency is an experimental attribution method showing which "
                "waveform segments influenced the neural network's unconstrained output logit. "
                "It is an indication of model sensitivity, not a clinically validated explanation "
                "or electrophysiological diagnosis."
            )
        }


# Global singleton instance for app-level reuse
_GLOBAL_ENGINE: Optional[InferenceEngine] = None


def get_inference_engine(
    base_dir: Path = DEFAULT_BASE_DIR,
    device: Optional[torch.device] = None
) -> InferenceEngine:
    """Return the global cached InferenceEngine singleton."""
    global _GLOBAL_ENGINE
    if _GLOBAL_ENGINE is None:
        _GLOBAL_ENGINE = InferenceEngine(base_dir=base_dir, device=device)
    return _GLOBAL_ENGINE

