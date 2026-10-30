"""EchoNext SHD - Visualization Module.

Generates interactive, publication-grade Plotly visualizations inspired by
Plumeform's minimal, refined editorial aesthetic:
- Restrained color palette (Deep Ink, Botanical Pine, Terracotta, Soft Slate)
- Generous whitespace and subtle hairline gridlines
- High-legibility typography ("Plus Jakarta Sans", "Inter")
- 12-lead ECG waveform inspection (single lead, 6x2 clinical grid, stacked rhythm view)
- Six-target SHD predicted probabilities on a 0–100% scale with validation decision thresholds
- Experimental Gradient x Input saliency explainability with influential time region highlighting
- Verified research evaluation benchmarks and demographic fairness auditing
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SAMPLING_RATE = 250
TOTAL_SAMPLES = 2500
TIME_AXIS = np.arange(TOTAL_SAMPLES) / float(SAMPLING_RATE)  # 0.0 to 10.0 seconds

# Refined Editorial & Scientific Color Palette (Plumeform-inspired)
COLOR_INK = "#18181B"          # Deep primary ink for signals, bold labels, threshold pins
COLOR_CHARCOAL = "#27272A"     # Secondary headings and primary axes
COLOR_SLATE = "#52525B"        # Body text and axis titles
COLOR_MUTED = "#71717A"        # Eyebrows, subtle captions, helper labels
COLOR_BORDER = "#E4E4E7"       # Hairline card and chart borders
COLOR_GRID = "#F4F4F5"         # Subtle hairline gridlines
COLOR_SURFACE = "#FFFFFF"      # Crisp pure white plot background

COLOR_PINE = "#0F766E"         # Botanical pine/teal for normal probabilities and active lines
COLOR_PINE_TINT = "rgba(15, 118, 110, 0.12)"  # Translucent fill
COLOR_TERRACOTTA = "#DC2626"   # Refined terracotta/coral for conditions exceeding threshold
COLOR_AMBER = "#D97706"        # Warm amber for AUPRC and secondary curves
COLOR_LIGHT_BAR = "#CBD5E1"    # Neutral slate for validation bars

FONT_FAMILY = "'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif"


def create_ecg_preview_plot(
    waveform: np.ndarray,
    selected_lead: str = "Lead II (Rhythm)"
) -> go.Figure:
    """Generate interactive Plotly figure for 12-lead ECG waveform inspection.
    
    Renders with precision scientific aesthetic:
    - High-contrast anti-aliased signal trace in deep ink
    - Delicate hairline time grid
    - Exact 10.0-second timeline (250 Hz, 2500 samples)
    - Full zoom, pan, hover, and reset functionality
    
    Args:
        waveform: Shape (12, 2500)
        selected_lead: Specific lead name, 'All 12 Leads (Grid 6x2)', or 'All 12 Leads (Stacked)'
    """
    if waveform.ndim == 3:
        waveform = waveform[0]

    fig = go.Figure()

    if selected_lead == "All 12 Leads (Grid 6x2)":
        fig = make_subplots(
            rows=6,
            cols=2,
            subplot_titles=[f"Lead {name}" for name in LEAD_NAMES],
            vertical_spacing=0.065,
            horizontal_spacing=0.075
        )
        for i, lead_name in enumerate(LEAD_NAMES):
            row = (i % 6) + 1
            col = (i // 6) + 1
            fig.add_trace(
                go.Scatter(
                    x=TIME_AXIS,
                    y=waveform[i],
                    mode="lines",
                    name=f"Lead {lead_name}",
                    line=dict(color=COLOR_INK, width=1.15),
                    hovertemplate=f"<b>Lead {lead_name}</b><br>Time: %{{x:.2f}} s<br>Amplitude: %{{y:.3f}}<extra></extra>"
                ),
                row=row,
                col=col
            )
            fig.update_xaxes(
                title_text="Time (s)" if row == 6 else "",
                title_font=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
                tickfont=dict(size=9, color=COLOR_MUTED, family=FONT_FAMILY),
                showgrid=True,
                gridcolor=COLOR_GRID,
                gridwidth=0.8,
                zeroline=False,
                range=[0.0, 10.0],
                row=row,
                col=col
            )
            fig.update_yaxes(
                tickfont=dict(size=9, color=COLOR_MUTED, family=FONT_FAMILY),
                showgrid=True,
                gridcolor=COLOR_GRID,
                gridwidth=0.8,
                zeroline=True,
                zerolinecolor=COLOR_BORDER,
                zerolinewidth=0.8,
                row=row,
                col=col
            )
        fig.update_layout(
            height=860,
            showlegend=False,
            margin=dict(l=35, r=35, t=45, b=35),
            plot_bgcolor=COLOR_SURFACE,
            paper_bgcolor=COLOR_SURFACE,
            font=dict(family=FONT_FAMILY)
        )

    elif selected_lead == "All 12 Leads (Stacked)":
        fig = make_subplots(
            rows=12,
            cols=1,
            subplot_titles=[f"Lead {name}" for name in LEAD_NAMES],
            vertical_spacing=0.025,
            shared_xaxes=True
        )
        for i, lead_name in enumerate(LEAD_NAMES):
            fig.add_trace(
                go.Scatter(
                    x=TIME_AXIS,
                    y=waveform[i],
                    mode="lines",
                    name=f"Lead {lead_name}",
                    line=dict(color=COLOR_INK, width=1.05),
                    hovertemplate=f"<b>Lead {lead_name}</b><br>Time: %{{x:.2f}} s<br>Amplitude: %{{y:.3f}}<extra></extra>"
                ),
                row=i + 1,
                col=1
            )
            fig.update_yaxes(
                tickfont=dict(size=8, color=COLOR_MUTED, family=FONT_FAMILY),
                showgrid=True,
                gridcolor=COLOR_GRID,
                gridwidth=0.8,
                zeroline=True,
                zerolinecolor=COLOR_BORDER,
                zerolinewidth=0.8,
                row=i + 1,
                col=1
            )
        fig.update_xaxes(
            title_text="Time (seconds)",
            title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
            tickfont=dict(size=9, color=COLOR_MUTED, family=FONT_FAMILY),
            showgrid=True,
            gridcolor=COLOR_GRID,
            gridwidth=0.8,
            zeroline=False,
            range=[0.0, 10.0],
            row=12,
            col=1
        )
        fig.update_layout(
            height=1050,
            showlegend=False,
            margin=dict(l=35, r=35, t=40, b=35),
            plot_bgcolor=COLOR_SURFACE,
            paper_bgcolor=COLOR_SURFACE,
            font=dict(family=FONT_FAMILY)
        )

    else:
        # Focus on single lead (Lead II rhythm strip by default)
        lead_clean = selected_lead.split()[0].replace("Lead", "").strip()
        lead_idx = 1
        for i, name in enumerate(LEAD_NAMES):
            if name.lower() == lead_clean.lower() or f"lead {name.lower()}" == selected_lead.lower():
                lead_idx = i
                break

        fig.add_trace(
            go.Scatter(
                x=TIME_AXIS,
                y=waveform[lead_idx],
                mode="lines",
                name=f"Lead {LEAD_NAMES[lead_idx]}",
                line=dict(color=COLOR_INK, width=1.45),
                hovertemplate="Time: <b>%{x:.2f} s</b><br>Amplitude: <b>%{y:.3f}</b><extra></extra>"
            )
        )
        fig.update_layout(
            title=dict(
                text=f"ECG Signal Inspection — Lead {LEAD_NAMES[lead_idx]} (10.0 s @ 250 Hz)",
                font=dict(size=14, color=COLOR_INK, family=FONT_FAMILY)
            ),
            xaxis=dict(
                title="Time (seconds)",
                title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
                tickfont=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
                showgrid=True,
                gridcolor=COLOR_GRID,
                gridwidth=0.8,
                zeroline=False,
                dtick=1.0,
                range=[0.0, 10.0]
            ),
            yaxis=dict(
                title="Signal Amplitude",
                title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
                tickfont=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
                showgrid=True,
                gridcolor=COLOR_GRID,
                gridwidth=0.8,
                zeroline=True,
                zerolinecolor=COLOR_BORDER,
                zerolinewidth=0.8
            ),
            height=320,
            margin=dict(l=45, r=25, t=45, b=45),
            plot_bgcolor=COLOR_SURFACE,
            paper_bgcolor=COLOR_SURFACE,
            font=dict(family=FONT_FAMILY)
        )

    return fig


def create_shd_probability_chart(results: Dict[str, Any]) -> go.Figure:
    """Generate horizontal bar chart comparing predicted probabilities against decision thresholds.
    
    Refined Plumeform editorial presentation:
    - 6 targets on a clean 0–100% scale
    - Subdued botanical pine for below-threshold, soft terracotta for positive
    - Crisp dark ink threshold pin markers
    - Clean typography and generous margins
    """
    labels = list(results["probabilities"].keys())
    probs = [results["probabilities"][lbl] * 100.0 for lbl in labels]
    thresholds = [results["thresholds"][lbl] * 100.0 for lbl in labels]
    classifications = [results["classifications"][lbl] for lbl in labels]
    descriptions = results.get("target_descriptions", {})

    y_labels = [
        f"<b>{lbl}</b><br><span style='font-size:10.5px;color:#71717A;'>{descriptions.get(lbl, '')}</span>"
        for lbl in labels
    ]

    bar_colors = [COLOR_TERRACOTTA if c else COLOR_PINE for c in classifications]

    fig = go.Figure()

    # Probability Bars
    fig.add_trace(
        go.Bar(
            y=y_labels,
            x=probs,
            orientation="h",
            name="Predicted Probability",
            marker=dict(color=bar_colors, opacity=0.92, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>Predicted Probability: <b>%{x:.1f}%</b><extra></extra>"
        )
    )

    # Decision Threshold Markers (clean vertical lines)
    fig.add_trace(
        go.Scatter(
            y=y_labels,
            x=thresholds,
            mode="markers",
            name="Validation Decision Threshold",
            marker=dict(
                symbol="line-ns",
                size=32,
                color=COLOR_INK,
                line=dict(width=3.2, color=COLOR_INK)
            ),
            hovertemplate="<b>%{y}</b><br>Decision Threshold: <b>%{x:.1f}%</b><extra></extra>"
        )
    )

    fig.update_layout(
        title=dict(
            text="Predicted Probability vs. Validation Decision Threshold",
            font=dict(size=14, color=COLOR_INK, family=FONT_FAMILY)
        ),
        xaxis=dict(
            title="Probability / Threshold Percentage (%)",
            title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
            tickfont=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
            range=[0.0, 100.0],
            dtick=20,
            ticksuffix="%",
            gridcolor=COLOR_GRID,
            gridwidth=0.8,
            zeroline=False
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=11, color=COLOR_INK, family=FONT_FAMILY)
        ),
        height=450,
        margin=dict(l=230, r=30, t=55, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10.5, color=COLOR_SLATE, family=FONT_FAMILY)
        ),
        plot_bgcolor=COLOR_SURFACE,
        paper_bgcolor=COLOR_SURFACE,
        font=dict(family=FONT_FAMILY)
    )

    return fig


def create_saliency_plot(
    saliency_data: Dict[str, Any],
    selected_lead: str = "Lead II (Rhythm)",
    percentile_threshold: float = 90.0
) -> go.Figure:
    """Generate interactive Plotly figure for Gradient x Input saliency explainability.
    
    Displays the continuous ECG waveform with top influential attribution regions
    highlighted, plus an aligned continuous attribution profile.
    
    Args:
        saliency_data: Dictionary returned by InferenceEngine.explain_ecg_saliency()
        selected_lead: Name of lead to inspect
        percentile_threshold: Cutoff percentile for highlighting (default: 90.0)
    """
    raw_ecg = saliency_data["raw_ecg"]
    saliency = saliency_data["saliency"]
    target = saliency_data["target_label"]
    desc = saliency_data.get("target_description", target)
    prob = saliency_data["predicted_probability"]

    lead_clean = selected_lead.split()[0].replace("Lead", "").strip()
    lead_idx = 1
    for i, name in enumerate(LEAD_NAMES):
        if name.lower() == lead_clean.lower() or f"lead {name.lower()}" == selected_lead.lower():
            lead_idx = i
            break

    signal = raw_ecg[lead_idx]
    sal_lead = saliency[lead_idx]
    threshold_val = float(np.percentile(saliency, percentile_threshold))
    influential_mask = sal_lead >= threshold_val

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.68, 0.32],
        vertical_spacing=0.08,
        subplot_titles=[
            f"Waveform with Influential Time Regions Highlighted (Lead {LEAD_NAMES[lead_idx]})",
            "Gradient × Input Attribution Profile |grad · x|"
        ]
    )

    # 1. Base ECG signal
    fig.add_trace(
        go.Scatter(
            x=TIME_AXIS,
            y=signal,
            mode="lines",
            name="ECG Signal",
            line=dict(color=COLOR_INK, width=1.35),
            hovertemplate="Time: %{x:.2f} s<br>Amplitude: %{y:.3f}<extra></extra>"
        ),
        row=1,
        col=1
    )

    # 2. Highlighted Influential Segments
    highlight_signal = np.where(influential_mask, signal, np.nan)
    fig.add_trace(
        go.Scatter(
            x=TIME_AXIS,
            y=highlight_signal,
            mode="lines",
            name="Top 10% Influential Segments",
            line=dict(color=COLOR_TERRACOTTA, width=2.6),
            hovertemplate="Influential Segment<br>Time: %{x:.2f} s<br>Amplitude: %{y:.3f}<extra></extra>"
        ),
        row=1,
        col=1
    )

    # 3. Continuous Attribution Profile
    fig.add_trace(
        go.Scatter(
            x=TIME_AXIS,
            y=sal_lead,
            mode="lines",
            name="Attribution Magnitude",
            line=dict(color=COLOR_PINE, width=1.2),
            fill="tozeroy",
            fillcolor=COLOR_PINE_TINT,
            hovertemplate="Time: %{x:.2f} s<br>Saliency: %{y:.4f}<extra></extra>"
        ),
        row=2,
        col=1
    )

    # 90th percentile threshold line
    fig.add_hline(
        y=threshold_val,
        line_dash="dot",
        line_color=COLOR_TERRACOTTA,
        annotation_text="90th percentile cutoff",
        annotation_position="top right",
        annotation_font=dict(size=9.5, color=COLOR_TERRACOTTA, family=FONT_FAMILY),
        row=2,
        col=1
    )

    fig.update_xaxes(
        title_text="Time (seconds)",
        title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
        tickfont=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
        range=[0.0, 10.0],
        dtick=1.0,
        gridcolor=COLOR_GRID,
        gridwidth=0.8,
        row=2,
        col=1
    )
    fig.update_xaxes(showgrid=True, gridcolor=COLOR_GRID, gridwidth=0.8, row=1, col=1)
    fig.update_yaxes(
        title_text="Signal Amplitude",
        title_font=dict(size=10, color=COLOR_SLATE, family=FONT_FAMILY),
        tickfont=dict(size=9, color=COLOR_MUTED, family=FONT_FAMILY),
        gridcolor=COLOR_GRID,
        gridwidth=0.8,
        row=1,
        col=1
    )
    fig.update_yaxes(
        title_text="Attribution",
        title_font=dict(size=10, color=COLOR_SLATE, family=FONT_FAMILY),
        tickfont=dict(size=9, color=COLOR_MUTED, family=FONT_FAMILY),
        gridcolor=COLOR_GRID,
        gridwidth=0.8,
        row=2,
        col=1
    )

    fig.update_layout(
        title=dict(
            text=f"ECG Saliency Attribution for <b>{target}</b> ({desc}) — Model Probability: <b>{prob:.1%}</b>",
            font=dict(size=14, color=COLOR_INK, family=FONT_FAMILY)
        ),
        height=500,
        margin=dict(l=45, r=35, t=65, b=45),
        plot_bgcolor=COLOR_SURFACE,
        paper_bgcolor=COLOR_SURFACE,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1,
            font=dict(size=10, color=COLOR_SLATE, family=FONT_FAMILY)
        ),
        font=dict(family=FONT_FAMILY)
    )

    return fig


def create_model_comparison_chart(summary_data: List[Dict[str, Any]]) -> go.Figure:
    """Generate comparative performance bar chart from research_results/summary_test.csv."""
    models = [r["model"] for r in summary_data]
    test_auroc = [r["macro_AUROC"] for r in summary_data]
    val_auroc = [r["val_macro_AUROC"] for r in summary_data]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Validation Macro-AUROC (N=4,626)",
            x=models,
            y=val_auroc,
            marker_color=COLOR_LIGHT_BAR,
            hovertemplate="Model: <b>%{x}</b><br>Validation Macro-AUROC: <b>%{y:.4f}</b><extra></extra>"
        )
    )
    fig.add_trace(
        go.Bar(
            name="Held-Out Test Macro-AUROC (N=5,442)",
            x=models,
            y=test_auroc,
            marker_color=COLOR_PINE,
            hovertemplate="Model: <b>%{x}</b><br>Held-Out Test Macro-AUROC: <b>%{y:.4f}</b><extra></extra>"
        )
    )

    fig.update_layout(
        barmode="group",
        title=dict(
            text="Model Architecture Comparison & Ablation (Validation vs. Held-Out Test)",
            font=dict(size=14, color=COLOR_INK, family=FONT_FAMILY)
        ),
        yaxis=dict(
            title="Macro-AUROC",
            title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
            tickfont=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
            range=[0.70, 0.90],
            dtick=0.05,
            gridcolor=COLOR_GRID,
            gridwidth=0.8
        ),
        xaxis=dict(
            tickangle=-25,
            tickfont=dict(size=9.5, color=COLOR_SLATE, family=FONT_FAMILY)
        ),
        height=380,
        margin=dict(l=45, r=25, t=55, b=85),
        plot_bgcolor=COLOR_SURFACE,
        paper_bgcolor=COLOR_SURFACE,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10, color=COLOR_SLATE, family=FONT_FAMILY)
        ),
        font=dict(family=FONT_FAMILY)
    )
    return fig


def create_ensemble_vs_best_chart(data: List[Dict[str, Any]]) -> go.Figure:
    """Generate grouped bar chart comparing Single Best Model vs. 5-Model Ensemble from ensemble_vs_best.csv."""
    labels = [r["label"] for r in data]
    single_auroc = [r["best single (multimodal_cnn_full_s3)"] for r in data]
    ensemble_auroc = [r["ensemble of 5"] for r in data]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Single Best (multimodal_cnn_full_s3)",
            x=labels,
            y=single_auroc,
            marker_color=COLOR_LIGHT_BAR,
            hovertemplate="Target: <b>%{x}</b><br>Single Best AUROC: <b>%{y:.4f}</b><extra></extra>"
        )
    )
    fig.add_trace(
        go.Bar(
            name="5-Model Ensemble",
            x=labels,
            y=ensemble_auroc,
            marker_color=COLOR_PINE,
            hovertemplate="Target: <b>%{x}</b><br>Ensemble AUROC: <b>%{y:.4f}</b><extra></extra>"
        )
    )

    fig.update_layout(
        barmode="group",
        title=dict(
            text="Per-Target AUROC: Single Best Model vs. 5-Model Ensemble (Held-Out Test)",
            font=dict(size=14, color=COLOR_INK, family=FONT_FAMILY)
        ),
        yaxis=dict(
            title="Test AUROC",
            title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
            tickfont=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
            range=[0.70, 0.95],
            dtick=0.05,
            gridcolor=COLOR_GRID,
            gridwidth=0.8
        ),
        xaxis=dict(
            title="Condition Target",
            title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
            tickfont=dict(size=10, color=COLOR_INK, family=FONT_FAMILY)
        ),
        height=360,
        margin=dict(l=45, r=25, t=55, b=45),
        plot_bgcolor=COLOR_SURFACE,
        paper_bgcolor=COLOR_SURFACE,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10, color=COLOR_SLATE, family=FONT_FAMILY)
        ),
        font=dict(family=FONT_FAMILY)
    )
    return fig


def create_per_target_metrics_chart(ensemble_metrics_data: List[Dict[str, Any]]) -> go.Figure:
    """Generate multi-metric performance comparison on held-out test cohort from ensemble_metrics.csv."""
    labels = [r["label"] for r in ensemble_metrics_data]
    auroc = [r["auroc"] for r in ensemble_metrics_data]
    sens = [r["sensitivity"] for r in ensemble_metrics_data]
    spec = [r["specificity"] for r in ensemble_metrics_data]
    auprc = [r["auprc"] for r in ensemble_metrics_data]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="AUROC", x=labels, y=auroc, marker_color=COLOR_INK))
    fig.add_trace(go.Bar(name="Sensitivity", x=labels, y=sens, marker_color=COLOR_PINE))
    fig.add_trace(go.Bar(name="Specificity", x=labels, y=spec, marker_color="#0891B2"))
    fig.add_trace(go.Bar(name="AUPRC", x=labels, y=auprc, marker_color=COLOR_AMBER))

    fig.update_layout(
        barmode="group",
        title=dict(
            text="Ensemble Test Set Metrics (N=5,442 Held-Out Patients)",
            font=dict(size=14, color=COLOR_INK, family=FONT_FAMILY)
        ),
        yaxis=dict(
            title="Score (0.0 to 1.0)",
            title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
            tickfont=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
            range=[0.20, 1.0],
            dtick=0.10,
            gridcolor=COLOR_GRID,
            gridwidth=0.8
        ),
        xaxis=dict(
            title="Target Condition",
            title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
            tickfont=dict(size=10, color=COLOR_INK, family=FONT_FAMILY)
        ),
        height=380,
        margin=dict(l=45, r=25, t=55, b=45),
        plot_bgcolor=COLOR_SURFACE,
        paper_bgcolor=COLOR_SURFACE,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10, color=COLOR_SLATE, family=FONT_FAMILY)
        ),
        font=dict(family=FONT_FAMILY)
    )
    return fig


def create_subgroup_fairness_chart(subgroup_df: pd.DataFrame) -> go.Figure:
    """Generate grouped horizontal bar chart for demographic auditing from subgroup_auroc.csv."""
    df = subgroup_df.copy()
    df["display_group"] = df["by"].str.capitalize() + ": " + df["group"].str.capitalize() + " (N=" + df["n"].astype(str) + ")"

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=df["display_group"],
            x=df["macro_AUROC"],
            orientation="h",
            marker=dict(color=COLOR_PINE, opacity=0.88),
            hovertemplate="Subgroup: <b>%{y}</b><br>Macro-AUROC: <b>%{x:.4f}</b><extra></extra>"
        )
    )

    # Reference benchmark line at overall macro AUROC (0.840)
    fig.add_vline(
        x=0.840,
        line_dash="dash",
        line_color=COLOR_INK,
        annotation_text="Overall Macro-AUROC (0.840)",
        annotation_position="top right",
        annotation_font=dict(size=9.5, color=COLOR_INK, family=FONT_FAMILY)
    )

    fig.update_layout(
        title=dict(
            text="Demographic Fairness & Subgroup Auditing (Held-Out Test Data)",
            font=dict(size=14, color=COLOR_INK, family=FONT_FAMILY)
        ),
        xaxis=dict(
            title="Macro-AUROC",
            title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
            tickfont=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
            range=[0.70, 0.90],
            dtick=0.05,
            gridcolor=COLOR_GRID,
            gridwidth=0.8
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=10, color=COLOR_CHARCOAL, family=FONT_FAMILY)
        ),
        height=520,
        margin=dict(l=230, r=35, t=55, b=45),
        plot_bgcolor=COLOR_SURFACE,
        paper_bgcolor=COLOR_SURFACE,
        font=dict(family=FONT_FAMILY)
    )
    return fig


def create_training_history_chart(history_data: List[Dict[str, Any]]) -> go.Figure:
    """Generate dual-axis training convergence plot from history json."""
    epochs = [r["epoch"] for r in history_data]
    train_loss = [r["train_loss"] for r in history_data]
    val_auroc = [r["val_macro_auroc"] for r in history_data]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=train_loss,
            name="Training Loss (Masked BCE)",
            mode="lines+markers",
            line=dict(color=COLOR_TERRACOTTA, width=1.8),
            marker=dict(size=5.5),
            hovertemplate="Epoch %{x}<br>Train Loss: <b>%{y:.4f}</b><extra></extra>"
        ),
        secondary_y=False
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=val_auroc,
            name="Validation Macro-AUROC",
            mode="lines+markers",
            line=dict(color=COLOR_PINE, width=2.0),
            marker=dict(size=5.5),
            hovertemplate="Epoch %{x}<br>Val Macro-AUROC: <b>%{y:.4f}</b><extra></extra>"
        ),
        secondary_y=True
    )

    fig.update_xaxes(
        title_text="Training Epoch",
        title_font=dict(size=11, color=COLOR_SLATE, family=FONT_FAMILY),
        tickfont=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
        dtick=1,
        gridcolor=COLOR_GRID,
        gridwidth=0.8
    )
    fig.update_yaxes(
        title_text="Masked BCE Loss",
        title_font=dict(size=10.5, color=COLOR_TERRACOTTA, family=FONT_FAMILY),
        tickfont=dict(size=9.5, color=COLOR_TERRACOTTA, family=FONT_FAMILY),
        gridcolor=COLOR_GRID,
        gridwidth=0.8,
        secondary_y=False
    )
    fig.update_yaxes(
        title_text="Validation Macro-AUROC",
        title_font=dict(size=10.5, color=COLOR_PINE, family=FONT_FAMILY),
        tickfont=dict(size=9.5, color=COLOR_PINE, family=FONT_FAMILY),
        gridcolor=COLOR_GRID,
        gridwidth=0.8,
        secondary_y=True
    )

    fig.update_layout(
        title=dict(
            text="multimodal_cnn_full_s3 Training Convergence (12 Epochs)",
            font=dict(size=14, color=COLOR_INK, family=FONT_FAMILY)
        ),
        height=380,
        margin=dict(l=55, r=55, t=55, b=45),
        plot_bgcolor=COLOR_SURFACE,
        paper_bgcolor=COLOR_SURFACE,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10, color=COLOR_SLATE, family=FONT_FAMILY)
        ),
        font=dict(family=FONT_FAMILY)
    )
    return fig
