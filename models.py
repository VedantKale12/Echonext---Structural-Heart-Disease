"""EchoNext SHD - Model Architecture Definitions.

Reproduces the exact PyTorch neural network architectures from the research notebook:
- ResBlock: 1D Residual Convolutional Block
- ECGCNN: 1D ResNet ECG feature extractor
- ECGTransformer: 1D Convolutional Stem + Transformer Encoder
- HeartNet: Modular multimodal fusion network combining ECG & clinical tabular streams
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

GROUP_DIMS = {
    "demo": 2,
    "rates": 3,
    "intervals": 4,
    "setting": 4
}
ALL_GROUPS = tuple(GROUP_DIMS.keys())


class ResBlock(nn.Module):
    """1D Residual convolutional block with optional projection shortcut."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = (
            None
            if (cin == cout and stride == 1)
            else nn.Sequential(
                nn.Conv1d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm1d(cout)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class ECGCNN(nn.Module):
    """1D ResNet encoder for 12-lead ECG waveforms (12, 2500) -> (B, d)."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, 32, 15, 2, 7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        self.layers = nn.Sequential(
            ResBlock(32, 64, 2),
            ResBlock(64, 96, 2),
            ResBlock(96, 128, 2),
            ResBlock(128, 128, 2)
        )
        self.proj = nn.Sequential(
            nn.Linear(256, d),
            nn.GELU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layers(self.stem(x))
        # Concatenate mean and max global pooling across temporal dimension
        pooled = torch.cat([x.mean(-1), x.amax(-1)], 1)
        return self.proj(pooled)


class ECGTransformer(nn.Module):
    """Transformer encoder for 12-lead ECG waveforms."""

    def __init__(
        self,
        d: int = 128,
        depth: int = 3,
        heads: int = 4,
        max_tokens: int = 250
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, 64, 15, 5, 7, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, d, 5, 2, 2, bias=False),
            nn.BatchNorm1d(d),
            nn.GELU()
        )  # Downsamples 2500 -> 250 tokens
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, max_tokens + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d,
            heads,
            4 * d,
            0.1,
            batch_first=True,
            norm_first=True,
            activation="gelu"
        )
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.stem(x).transpose(1, 2)  # (B, T, d)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos[:, : t.shape[1] + 1]
        return self.norm(self.enc(t)[:, 0])


def tab_mlp(i: int, d: int) -> nn.Sequential:
    """Feedforward MLP mapping a tabular feature group of dimension i to dimension d."""
    return nn.Sequential(
        nn.Linear(i, 64),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(64, d),
        nn.LayerNorm(d)
    )


class HeartNet(nn.Module):
    """Multimodal neural network fusing 12-lead ECG and grouped clinical tabular features."""

    def __init__(
        self,
        ecg: Optional[str] = "cnn",
        groups: Tuple[str, ...] = (),
        n_out: int = 6,
        d: int = 128,
        mod_drop: float = 0.0
    ):
        super().__init__()
        self.groups = tuple(groups)
        self.mod_drop = mod_drop

        if ecg == "cnn":
            self.ecg_enc = ECGCNN(d)
        elif ecg == "transformer":
            self.ecg_enc = ECGTransformer(d)
        elif ecg is None:
            self.ecg_enc = None
        else:
            raise ValueError(f"Unknown ecg encoder type: {ecg}. Expected 'cnn', 'transformer', or None.")

        self.tab_enc = nn.ModuleDict({
            g: tab_mlp(GROUP_DIMS[g], d) for g in self.groups
        })
        self.n_tok = (1 if self.ecg_enc is not None else 0) + len(self.groups)
        self.fuse = len(self.groups) > 0

        if self.fuse:
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.mod_emb = nn.Parameter(torch.randn(1, self.n_tok, d) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d,
                4,
                2 * d,
                0.1,
                batch_first=True,
                norm_first=True,
                activation="gelu"
            )
            self.fusion = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(0.2),
            nn.Linear(d, n_out)
        )

    def forward(
        self,
        ecg: Optional[torch.Tensor],
        tab: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        toks = []
        if self.ecg_enc is not None:
            if ecg is None:
                raise ValueError("Model requires ECG waveform input, but ecg was None.")
            toks.append(self.ecg_enc(ecg))

        if self.groups:
            if tab is None:
                raise ValueError("Model requires tabular inputs, but tab was None.")
            for g in self.groups:
                if g not in tab:
                    raise ValueError(f"Missing required tabular group: '{g}'")
                toks.append(self.tab_enc[g](tab[g]))

        if not self.fuse:
            return self.head(toks[0])

        x = torch.stack(toks, 1) + self.mod_emb
        pad = None
        if self.training and self.mod_drop > 0:
            # Modality dropout during training (CLS token is never dropped)
            drop = torch.rand(x.shape[0], x.shape[1], device=x.device) < self.mod_drop
            pad = torch.cat(
                [torch.zeros(x.shape[0], 1, dtype=torch.bool, device=x.device), drop], 1
            )

        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1)
        return self.head(self.fusion(x, src_key_padding_mask=pad)[:, 0])


EXPERIMENT_SPECS = {
    "cnn_ecg_only": dict(ecg="cnn", groups=()),
    "transformer_ecg_only": dict(ecg="transformer", groups=()),
    "tabular_only": dict(ecg=None, groups=ALL_GROUPS),
    "cnn_ecg_demo": dict(ecg="cnn", groups=("demo",)),
    "multimodal_cnn_full": dict(ecg="cnn", groups=ALL_GROUPS),
    "multimodal_transformer_full": dict(ecg="transformer", groups=ALL_GROUPS),
    "multimodal_cnn_full_s2": dict(ecg="cnn", groups=ALL_GROUPS),
    "multimodal_cnn_full_s3": dict(ecg="cnn", groups=ALL_GROUPS),
}


def build_model(
    spec_or_name: Union[str, Dict[str, Any]],
    d: int = 128,
    n_out: int = 6,
    mod_drop: float = 0.0
) -> HeartNet:
    """Build a HeartNet instance matching the specified experiment configuration."""
    if isinstance(spec_or_name, str):
        if spec_or_name not in EXPERIMENT_SPECS:
            raise KeyError(
                f"Unknown experiment name '{spec_or_name}'. "
                f"Supported: {list(EXPERIMENT_SPECS.keys())}"
            )
        spec = EXPERIMENT_SPECS[spec_or_name]
    else:
        spec = spec_or_name

    return HeartNet(
        ecg=spec.get("ecg"),
        groups=tuple(spec.get("groups", ())),
        n_out=n_out,
        d=d,
        mod_drop=mod_drop
    )

