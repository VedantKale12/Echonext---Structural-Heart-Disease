"""EchoNext SHD - Clinical Research Dashboard.

Multimodal AI Framework for ECG-Based Detection of Structural Heart Disease.
Visual language inspired by Plumeform's minimal, refined editorial aesthetic:
- Warm paper/neutral stone backgrounds (#FAFAF9) and pure white elevated surfaces (#FFFFFF)
- Deep ink typography with high-contrast editorial hierarchy
- Restrained botanical pine accents (#0F766E) and muted terracotta (#DC2626)
- Hairline borders (1px solid #E7E5E4) and generous whitespace
- Precision scientific data presentation and interactive Plotly figures
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
import streamlit as st

from inference import get_inference_engine
from preprocessing import EXPECTED_LEADS, EXPECTED_SAMPLES, SETTINGS
from reporting import (
    generate_csv_report,
    generate_pdf_report,
    generate_record_reference
)
from validation import EXPECTED_LABELS, EXPECTED_TARGET_NAMES
from visualization import (
    create_ecg_preview_plot,
    create_shd_probability_chart,
    create_saliency_plot,
    create_model_comparison_chart,
    create_ensemble_vs_best_chart,
    create_per_target_metrics_chart,
    create_subgroup_fairness_chart,
    create_training_history_chart,
    LEAD_NAMES
)

ROOT_DIR = Path(__file__).resolve().parent
CONFIG_DIR = ROOT_DIR / "config"
RESULTS_DIR = ROOT_DIR / "research_results"

# Page Configuration
st.set_page_config(
    page_title="EchoNext SHD — Multimodal AI Research Platform",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Plumeform-Inspired Editorial & Scientific Aesthetic)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400;1,6..72,500&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-main: #FAFAF9;
        --bg-surface: #FFFFFF;
        --bg-subtle: #F5F5F4;
        --border-color: #E7E5E4;
        --border-subtle: #F0EFEB;
        --text-primary: #18181B;
        --text-secondary: #52525B;
        --text-muted: #71717A;
        --accent-pine: #0F766E;
        --accent-pine-light: #F0FDFA;
        --accent-alert: #DC2626;
        --accent-alert-light: #FEF2F2;
    }

    /* Base HTML & Typography */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #18181B;
        background-color: #FAFAF9;
        -webkit-font-smoothing: antialiased;
    }

    .stApp {
        background-color: #FAFAF9;
    }

    /* Header Bar & Main Container Spacing (Prevents Header Overlap) */
    header[data-testid="stHeader"] {
        background-color: rgba(250, 250, 249, 0.92) !important;
        backdrop-filter: blur(8px) !important;
        border-bottom: 1px solid rgba(231, 229, 228, 0.6) !important;
        z-index: 999 !important;
    }

    .block-container {
        padding-top: 5.25rem !important;
        padding-bottom: 3.5rem !important;
        max-width: 1240px !important;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #F5F5F4 !important;
        border-right: 1px solid #E7E5E4 !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 3.5rem !important;
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
    }

    /* Brand Header in Sidebar */
    .brand-eyebrow {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.65rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #0F766E;
        margin-bottom: 2px;
    }
    .brand-title {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.45rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: #18181B;
        margin-bottom: 2px;
    }
    .brand-subtitle {
        font-size: 0.76rem;
        line-height: 1.4;
        color: #71717A;
        margin-bottom: 16px;
    }

    /* Navigation Radio Items */
    div[data-testid="stRadio"] > div {
        gap: 4px !important;
    }
    div[data-testid="stRadio"] label {
        background: transparent !important;
        border-radius: 8px !important;
        padding: 6px 12px !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        color: #3F3F46 !important;
        transition: all 0.15s ease-in-out !important;
    }
    div[data-testid="stRadio"] label:hover {
        background: #EAEAE8 !important;
        color: #18181B !important;
    }

    /* Sidebar Config Box */
    .sidebar-config-box {
        background: #FFFFFF;
        border: 1px solid #E7E5E4;
        border-radius: 10px;
        padding: 14px;
        margin-top: 14px;
        margin-bottom: 14px;
    }
    .sidebar-config-title {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #71717A;
        margin-bottom: 8px;
    }

    /* Editorial Page Headers */
    .editorial-eyebrow {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.10em;
        color: #0F766E;
        margin-bottom: 4px;
    }
    .editorial-heading {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 2.15rem;
        font-weight: 500;
        letter-spacing: -0.025em;
        color: #18181B;
        margin-bottom: 6px;
        line-height: 1.25;
    }
    .editorial-heading .serif-italic {
        font-style: italic;
        color: #0F766E;
    }
    .editorial-subheading {
        font-size: 0.94rem;
        line-height: 1.6;
        color: #52525B;
        max-width: 820px;
        margin-bottom: 24px;
    }

    /* Plumeform Editorial Disclaimer Banner */
    .disclaimer-banner {
        background-color: #FDFBF7;
        border: 1px solid #E8DFD1;
        border-radius: 10px;
        padding: 14px 18px;
        margin-top: 0.5rem;
        margin-bottom: 24px;
        display: flex;
        flex-direction: column;
        gap: 4px;
        position: relative;
        z-index: 1;
    }
    .disclaimer-badge {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #854D0E;
    }
    .disclaimer-text {
        font-size: 0.82rem;
        line-height: 1.45;
        color: #57300A;
    }

    /* Clean Metric KPI Cards */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E7E5E4;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        border-color: #D4D4D8;
        box-shadow: 0 2px 4px rgba(24, 24, 27, 0.03);
    }
    .metric-eyebrow {
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #71717A;
        margin-bottom: 4px;
    }
    .metric-value {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #18181B;
        line-height: 1.2;
    }
    .metric-subtitle {
        font-size: 0.76rem;
        font-weight: 500;
        color: #0F766E;
        margin-top: 4px;
    }

    /* Surface Panel / Section Container */
    .surface-panel {
        background: #FFFFFF;
        border: 1px solid #E7E5E4;
        border-radius: 12px;
        padding: 22px 24px;
        margin-bottom: 20px;
    }
    .surface-header {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.25rem;
        font-weight: 600;
        letter-spacing: -0.015em;
        color: #18181B;
        margin-bottom: 4px;
    }
    .surface-subheader {
        font-size: 0.82rem;
        color: #71717A;
        margin-bottom: 16px;
    }

    /* Status Pills & Badges */
    .badge-positive {
        background-color: #FEF2F2;
        border: 1px solid #FEE2E2;
        color: #B91C1C;
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        display: inline-block;
    }
    .badge-negative {
        background-color: #F0FDF4;
        border: 1px solid #CCFBF1;
        color: #0F766E;
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        display: inline-block;
    }
    .badge-neutral {
        background-color: #F4F4F5;
        border: 1px solid #E4E4E7;
        color: #52525B;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 500;
        font-family: 'JetBrains Mono', monospace;
        display: inline-block;
    }

    /* Target Findings Card */
    .target-card {
        background: #FFFFFF;
        border: 1px solid #E7E5E4;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
        transition: border-color 0.2s ease;
    }
    .target-card:hover {
        border-color: #D4D4D8;
    }

    /* Academic Callout / Methodology Note */
    .editorial-callout {
        background-color: #F5F5F4;
        border-left: 3px solid #0F766E;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        font-size: 0.83rem;
        line-height: 1.5;
        color: #3F3F46;
        margin-top: 14px;
        margin-bottom: 16px;
    }

    /* Refined Streamlit Buttons */
    div.stButton > button {
        border-radius: 8px !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        letter-spacing: -0.01em !important;
        padding: 0.45rem 1.15rem !important;
        transition: all 0.15s ease-in-out !important;
        border: 1px solid #E4E4E7 !important;
    }
    div.stButton > button[kind="primary"] {
        background-color: #18181B !important;
        border: 1px solid #18181B !important;
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #27272A !important;
        border-color: #27272A !important;
        box-shadow: 0 2px 6px rgba(24, 24, 27, 0.08) !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #F4F4F5 !important;
        border-color: #D4D4D8 !important;
    }

    /* Form Controls & Inputs */
    div[data-baseweb="input"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E4E4E7 !important;
        border-radius: 8px !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
    }
    div[data-baseweb="input"]:focus-within {
        border-color: #0F766E !important;
        box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.08) !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #E4E4E7 !important;
        border-radius: 8px !important;
    }
    label[data-testid="stWidgetLabel"] p {
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        color: #27272A !important;
        margin-bottom: 2px !important;
    }

    /* Streamlit Tabs */
    button[data-baseweb="tab"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        color: #71717A !important;
        border-bottom-width: 2px !important;
        padding-bottom: 10px !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #18181B !important;
        border-bottom-color: #0F766E !important;
        font-weight: 600 !important;
    }

    /* Clean Hairline Dividers */
    hr {
        border-color: #E7E5E4 !important;
        margin-top: 1.5rem !important;
        margin-bottom: 1.5rem !important;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "nav" not in st.session_state:
    st.session_state["nav"] = "Dashboard"
if "ecg_waveform" not in st.session_state:
    st.session_state["ecg_waveform"] = None
if "ecg_source_name" not in st.session_state:
    st.session_state["ecg_source_name"] = None
if "clinical_inputs" not in st.session_state:
    st.session_state["clinical_inputs"] = {}
if "latest_results" not in st.session_state:
    st.session_state["latest_results"] = None
if "use_ensemble" not in st.session_state:
    st.session_state["use_ensemble"] = False
if "saliency_result" not in st.session_state:
    st.session_state["saliency_result"] = None
if "record_ref" not in st.session_state:
    st.session_state["record_ref"] = None


# Helper to generate deterministic sample patient profiles
def load_sample_profile(profile_id: int) -> None:
    """Load pre-configured sample clinical record and synthetic 12-lead waveform."""
    if profile_id == 1:
        # Step 12b Test Record #0 (High Risk Profile)
        st.session_state["clinical_inputs"] = {
            "age_at_ecg": 76.0,
            "sex": "male",
            "ventricular_rate": 96.0,
            "atrial_rate": 96.0,
            "pr_interval": 192.0,
            "qrs_duration": 96.0,
            "qt_corrected": 517.0,
            "location_setting": "inpatient"
        }
        rng = np.random.RandomState(42)
        st.session_state["ecg_waveform"] = rng.randn(12, 2500).astype(np.float32) * 0.4
        st.session_state["ecg_source_name"] = "Sample #1: Elderly Inpatient (High SHD Risk Profile)"
    elif profile_id == 2:
        # Low Risk Outpatient Profile
        st.session_state["clinical_inputs"] = {
            "age_at_ecg": 42.0,
            "sex": "female",
            "ventricular_rate": 68.0,
            "atrial_rate": 68.0,
            "pr_interval": 152.0,
            "qrs_duration": 86.0,
            "qt_corrected": 418.0,
            "location_setting": "outpatient"
        }
        rng = np.random.RandomState(99)
        st.session_state["ecg_waveform"] = rng.randn(12, 2500).astype(np.float32) * 0.3
        st.session_state["ecg_source_name"] = "Sample #2: Middle-Aged Outpatient (Normal Profile)"
    elif profile_id == 3:
        # Atrial Fibrillation Profile (Missing atrial rate & PR interval)
        st.session_state["clinical_inputs"] = {
            "age_at_ecg": 71.0,
            "sex": "male",
            "ventricular_rate": 112.0,
            "atrial_rate": None,  # unmeasurable
            "pr_interval": 0.0,   # unmeasurable
            "qrs_duration": 102.0,
            "qt_corrected": 465.0,
            "location_setting": "emergency"
        }
        rng = np.random.RandomState(777)
        st.session_state["ecg_waveform"] = rng.randn(12, 2500).astype(np.float32) * 0.5
        st.session_state["ecg_source_name"] = "Sample #3: Emergency Patient (AFib / Missing Conduction Intervals)"
    st.session_state["saliency_result"] = None


# Prominent Research Disclaimer
DISCLAIMER_TEXT = (
    "Research use only. This application provides experimental model predictions for "
    "research and educational purposes. It is not intended to diagnose, exclude, or treat "
    "disease and must not be used as the sole basis for clinical decisions."
)


# ==============================================================================
# SIDEBAR NAVIGATION
# ==============================================================================
with st.sidebar:
    st.markdown("""
    <div style='padding-bottom:12px;'>
        <div class='brand-eyebrow'>RESEARCH PROTOCOL</div>
        <div class='brand-title'>EchoNext <span style='font-style:italic;color:#0F766E;'>SHD</span></div>
        <div class='brand-subtitle'>Multimodal AI Framework for ECG-Based Structural Heart Disease Detection</div>
    </div>
    """, unsafe_allow_html=True)

    nav_options = [
        "Dashboard",
        "New ECG Analysis",
        "Results",
        "Model Information",
        "About the Research"
    ]
    
    current_index = nav_options.index(st.session_state["nav"]) if st.session_state["nav"] in nav_options else 0
    selected_nav = st.radio("Navigation", nav_options, index=current_index, label_visibility="collapsed")
    if selected_nav != st.session_state["nav"]:
        st.session_state["nav"] = selected_nav
        st.rerun()

    st.markdown("---")
    
    st.markdown("""
    <div class='sidebar-config-title'>INFERENCE ENGINE</div>
    """, unsafe_allow_html=True)
    use_ens = st.checkbox(
        "Use 5-Model Ensemble",
        value=st.session_state["use_ensemble"],
        help="Aggregates probabilities across all 5 trained ECG+tabular models with ensemble thresholds."
    )
    if use_ens != st.session_state["use_ensemble"]:
        st.session_state["use_ensemble"] = use_ens
        st.rerun()

    if st.session_state["use_ensemble"]:
        st.caption("Active: **5-Model Ensemble** (Macro-AUROC: 0.8466)")
    else:
        st.caption("Active: **Single Model (`multimodal_cnn_full_s3`)** (Macro-AUROC: 0.8400)")

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem;color:#71717A;line-height:1.45;'>
        <b>Cohort:</b> BIDMC EchoNext v1.1.1<br>
        <b>Validation:</b> N=4,626 | <b>Test:</b> N=5,442<br>
        <b>PhysioNet Project:</b> Multimodal SHD
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# SECTION 1: DASHBOARD
# ==============================================================================
if st.session_state["nav"] == "Dashboard":
    st.markdown(f"""
    <div class='disclaimer-banner'>
        <div class='disclaimer-badge'>[ INVESTIGATIONAL PROTOCOL · RESEARCH USE ONLY ]</div>
        <div class='disclaimer-text'>{DISCLAIMER_TEXT}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='editorial-eyebrow'>RESEARCH OVERVIEW</div>
    <div class='editorial-heading'>Multimodal Detection of <span class='serif-italic'>Structural Heart Disease</span></div>
    <div class='editorial-subheading'>
        Screen for echocardiogram-confirmed structural heart disease phenotypes from standard 12-lead ECG waveforms 
        and routine clinical measurements using multimodal deep neural networks.
    </div>
    """, unsafe_allow_html=True)

    # Top Status KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-eyebrow'>Active Checkpoint</div>
            <div class='metric-value'>CNN-S3</div>
            <div class='metric-subtitle'>multimodal_cnn_full_s3.pt</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-eyebrow'>Held-Out Macro-AUROC</div>
            <div class='metric-value'>0.840</div>
            <div class='metric-subtitle'>5-Model Ensemble: 0.847</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-eyebrow'>ECG Dimensions</div>
            <div class='metric-value'>12 × 2500</div>
            <div class='metric-subtitle'>10.0 seconds @ 250 Hz</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-eyebrow'>Screening Targets</div>
            <div class='metric-value'>6 Phenotypes</div>
            <div class='metric-subtitle'>Multi-Label Sigmoid Head</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Primary Action CTA Bar
    st.markdown("""
    <div class='surface-panel' style='background:#FFFFFF; border:1px solid #E7E5E4; display:flex; justify-content:space-between; align-items:center;'>
        <div>
            <div style='font-family:"Newsreader", Georgia, serif; font-size:1.2rem; font-weight:600; color:#18181B;'>Ready to evaluate an electrocardiogram?</div>
            <div style='font-size:0.84rem; color:#71717A; margin-top:2px;'>Upload a raw 12-lead waveform (.npy) or evaluate reference clinical benchmarks.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_cta1, col_cta2 = st.columns([1, 1])
    with col_cta1:
        if st.button("⚡ Start New Patient ECG Analysis", use_container_width=True, type="primary"):
            st.session_state["nav"] = "New ECG Analysis"
            st.rerun()
    with col_cta2:
        if st.button("🧠 Inspect Model Architecture & Research Benchmarks", use_container_width=True):
            st.session_state["nav"] = "Model Information"
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # Model Comparison & Metrics Table
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("""
        <div class='surface-header'>Architecture Benchmark & Ablation Study</div>
        <div class='surface-subheader'>Contrasting Validation Macro-AUROC (N=4,626) vs. Held-Out Test Macro-AUROC (N=5,442).</div>
        """, unsafe_allow_html=True)
        summary_csv = RESULTS_DIR / "summary_test.csv"
        if summary_csv.exists():
            df_summary = pd.read_csv(summary_csv)
            df_summary.rename(columns={"Unnamed: 0": "model"}, inplace=True)
            fig_comp = create_model_comparison_chart(df_summary.to_dict("records"))
            st.plotly_chart(fig_comp, use_container_width=True)
        else:
            st.info("Evaluation metrics file not found.")

    with c2:
        st.markdown("""
        <div class='surface-header'>Held-Out Test Cohort Performance</div>
        <div class='surface-subheader'>Target-by-target metrics evaluated on N=5,442 patients with validation thresholds.</div>
        """, unsafe_allow_html=True)
        per_label_csv = RESULTS_DIR / "ensemble_metrics.csv"
        if per_label_csv.exists():
            df_labels = pd.read_csv(per_label_csv)
            display_df = df_labels[["label", "prevalence", "auroc", "sensitivity", "specificity"]].copy()
            display_df["prevalence"] = (display_df["prevalence"] * 100).round(1).astype(str) + "%"
            display_df["auroc"] = display_df["auroc"].round(3)
            display_df["sensitivity"] = display_df["sensitivity"].round(3)
            display_df["specificity"] = display_df["specificity"].round(3)
            display_df.rename(columns={
                "label": "Target",
                "prevalence": "Prevalence",
                "auroc": "AUROC",
                "sensitivity": "Sensitivity",
                "specificity": "Specificity"
            }, inplace=True)
            st.dataframe(display_df, use_container_width=True, hide_index=True)


# ==============================================================================
# SECTION 2: NEW ECG ANALYSIS
# ==============================================================================
elif st.session_state["nav"] == "New ECG Analysis":
    st.markdown(f"""
    <div class='disclaimer-banner'>
        <div class='disclaimer-badge'>[ INVESTIGATIONAL PROTOCOL · RESEARCH USE ONLY ]</div>
        <div class='disclaimer-text'>{DISCLAIMER_TEXT}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='editorial-eyebrow'>INFERENCE WORKFLOW</div>
    <div class='editorial-heading'>New Patient <span class='serif-italic'>ECG Evaluation</span></div>
    <div class='editorial-subheading'>
        Provide a calibrated 12-lead ECG waveform array (.npy) and clinical measurements to execute 
        the multimodal neural network forward pass.
    </div>
    """, unsafe_allow_html=True)

    # Quick Sample Profile Loader
    st.markdown("""
    <div class='surface-header' style='font-size:1.05rem;'>Quick-Load Benchmark Profiles</div>
    <div class='surface-subheader'>Evaluate deterministic reference patient records to verify pipeline sensitivity.</div>
    """, unsafe_allow_html=True)

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    with col_s1:
        if st.button("Record #0: High Risk (AS/LVEF)", use_container_width=True):
            load_sample_profile(1)
            st.success("Loaded Sample #1 (Elderly Inpatient High Risk)")
            st.rerun()
    with col_s2:
        if st.button("Record #1: Normal / Low Risk", use_container_width=True):
            load_sample_profile(2)
            st.success("Loaded Sample #2 (Middle-Aged Outpatient)")
            st.rerun()
    with col_s3:
        if st.button("Record #2: AFib / Missing PR", use_container_width=True):
            load_sample_profile(3)
            st.success("Loaded Sample #3 (AFib Conduction Deficit)")
            st.rerun()
    with col_s4:
        if st.button("Clear Form & Waveform", use_container_width=True):
            st.session_state["ecg_waveform"] = None
            st.session_state["ecg_source_name"] = None
            st.session_state["clinical_inputs"] = {}
            st.session_state["latest_results"] = None
            st.session_state["saliency_result"] = None
            st.session_state["record_ref"] = None
            st.rerun()

    st.markdown("---")

    # ECG Waveform Upload & Validation
    st.markdown("""
    <div class='surface-header'>1. 12-Lead Electrocardiogram Waveform</div>
    <div class='surface-subheader'>Input tensor must have exactly 12 leads and 2,500 temporal samples (10.0 seconds at 250 Hz).</div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload raw ECG numpy array (.npy file matching shape (12, 2500))",
        type=["npy"],
        help="Must be a float32 array with 12 rows (leads) and 2500 columns (10.0 seconds at 250 Hz)."
    )

    if uploaded_file is not None:
        try:
            arr = np.load(uploaded_file)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.shape != (EXPECTED_LEADS, EXPECTED_SAMPLES):
                st.error(
                    f"Incompatible waveform shape {arr.shape}. "
                    f"Expected exactly ({EXPECTED_LEADS}, {EXPECTED_SAMPLES}) "
                    f"(12 leads, 2500 samples at 250 Hz)."
                )
            elif np.isnan(arr).any() or np.isinf(arr).any():
                st.error("Uploaded waveform contains NaN or infinite values.")
            else:
                st.session_state["ecg_waveform"] = arr.astype(np.float32)
                st.session_state["ecg_source_name"] = uploaded_file.name
                st.success(f"Loaded waveform '{uploaded_file.name}' ({EXPECTED_LEADS} leads × {EXPECTED_SAMPLES} samples).")
        except Exception as e:
            st.error(f"Failed to load .npy file: {e}")

    # Interactive ECG Preview Viewer
    if st.session_state["ecg_waveform"] is not None:
        st.markdown(f"**Loaded Signal Source:** `{st.session_state.get('ecg_source_name', 'Active Waveform')}`")
        lead_options = [
            "Lead II (Rhythm)", "Lead I", "Lead III", "Lead aVR", "Lead aVL", "Lead aVF",
            "Lead V1", "Lead V2", "Lead V3", "Lead V4", "Lead V5", "Lead V6",
            "All 12 Leads (Grid 6x2)", "All 12 Leads (Stacked)"
        ]
        lead_choice = st.selectbox("Select Waveform Inspection Mode", lead_options, index=0)
        fig_ecg = create_ecg_preview_plot(st.session_state["ecg_waveform"], selected_lead=lead_choice)
        st.plotly_chart(fig_ecg, use_container_width=True)
    else:
        st.info("No ECG waveform loaded. Upload a `.npy` file or select a reference profile above.")

    st.markdown("<br>", unsafe_allow_html=True)

    # Clinical Features Form
    st.markdown("""
    <div class='surface-header'>2. Clinical Metadata & Electrophysiological Measurements</div>
    <div class='surface-subheader'>Features are mapped into dedicated embedding sub-networks: Demographics, Heart Rates, Intervals, and Encounter Setting.</div>
    """, unsafe_allow_html=True)

    cin = st.session_state.get("clinical_inputs", {})

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown("##### Demographics & Setting (`demo`, `setting`)")
        age_val = float(cin.get("age_at_ecg", 65.0))
        age = st.number_input("Age at ECG (years)", min_value=1.0, max_value=120.0, value=age_val, step=1.0)
        
        sex_idx = 0 if str(cin.get("sex", "male")).lower().startswith("m") else 1
        sex = st.selectbox("Biological Sex", ["Male", "Female"], index=sex_idx)

        setting_default = str(cin.get("location_setting", "outpatient")).lower()
        setting_idx = SETTINGS.index(setting_default) if setting_default in SETTINGS else 2
        location_setting = st.selectbox(
            "Clinical Location Setting",
            [s.capitalize() for s in SETTINGS],
            index=setting_idx
        ).lower()

        vent_val = float(cin.get("ventricular_rate", 75.0))
        ventricular_rate = st.number_input("Ventricular Rate (bpm)", min_value=20.0, max_value=300.0, value=vent_val, step=1.0)

    with col_c2:
        st.markdown("##### Conduction & Rates (`rates`, `intervals`)")
        atrial_raw = cin.get("atrial_rate")
        atrial_is_missing = atrial_raw is None or float(atrial_raw) <= 0.0
        atrial_missing_toggle = st.checkbox("Atrial Rate Unmeasurable (e.g. AFib / Flutter)", value=atrial_is_missing)
        
        if atrial_missing_toggle:
            atrial_rate = None
            st.caption("Missing flag active: Value = 0.0, `atrial_rate_missing` = 1.0")
        else:
            def_atrial = float(atrial_raw) if (atrial_raw and not atrial_is_missing) else vent_val
            atrial_rate = st.number_input("Atrial Rate (bpm)", min_value=20.0, max_value=300.0, value=def_atrial, step=1.0)

        pr_raw = cin.get("pr_interval")
        pr_is_missing = pr_raw is None or float(pr_raw) <= 0.0
        pr_missing_toggle = st.checkbox("PR Interval Unmeasurable / Absent", value=pr_is_missing)
        
        if pr_missing_toggle:
            pr_interval = None
            st.caption("Missing flag active: Value = 0.0, `pr_interval_missing` = 1.0")
        else:
            def_pr = float(pr_raw) if (pr_raw and not pr_is_missing) else 160.0
            pr_interval = st.number_input("PR Interval (ms)", min_value=50.0, max_value=500.0, value=def_pr, step=1.0)

        qrs_val = float(cin.get("qrs_duration", 90.0))
        qrs_duration = st.number_input("QRS Duration (ms)", min_value=30.0, max_value=300.0, value=qrs_val, step=1.0)

        qtc_val = float(cin.get("qt_corrected", 430.0))
        qt_corrected = st.number_input("Corrected QT Interval (QTc in ms)", min_value=200.0, max_value=700.0, value=qtc_val, step=1.0)

    st.markdown("<br>", unsafe_allow_html=True)

    # Analyze Action Button
    if st.button("🚀 Execute Neural Network Forward Pass", type="primary", use_container_width=True):
        if st.session_state["ecg_waveform"] is None:
            st.error("Please load or upload an ECG waveform before analyzing.")
        else:
            clinical_dict = {
                "age_at_ecg": age,
                "sex": sex.lower(),
                "ventricular_rate": ventricular_rate,
                "atrial_rate": atrial_rate,
                "pr_interval": pr_interval,
                "qrs_duration": qrs_duration,
                "qt_corrected": qt_corrected,
                "location_setting": location_setting
            }
            st.session_state["clinical_inputs"] = clinical_dict
            st.session_state["saliency_result"] = None
            st.session_state["record_ref"] = generate_record_reference()

            try:
                with st.spinner("Executing multimodal neural network forward pass..."):
                    engine = get_inference_engine(base_dir=ROOT_DIR)
                    results = engine.predict(
                        st.session_state["ecg_waveform"],
                        clinical_dict,
                        use_ensemble=st.session_state["use_ensemble"]
                    )
                    st.session_state["latest_results"] = results
                    st.session_state["nav"] = "Results"
                    st.success("Analysis complete!")
                    st.rerun()
            except Exception as e:
                st.error(f"Inference failed: {e}")


# ==============================================================================
# SECTION 3: RESULTS
# ==============================================================================
elif st.session_state["nav"] == "Results":
    st.markdown(f"""
    <div class='disclaimer-banner'>
        <div class='disclaimer-badge'>[ INVESTIGATIONAL PROTOCOL · RESEARCH USE ONLY ]</div>
        <div class='disclaimer-text'>{DISCLAIMER_TEXT}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='editorial-eyebrow'>RESEARCH FINDINGS</div>
    <div class='editorial-heading'>Structural Heart Disease <span class='serif-italic'>Screening Output</span></div>
    <div class='editorial-subheading'>
        Model-predicted probabilities, validation-derived decision thresholds, and experimental feature attribution.
    </div>
    """, unsafe_allow_html=True)

    res = st.session_state.get("latest_results")
    if res is None:
        st.info("No analysis has been performed yet. Please visit **New ECG Analysis** to evaluate an ECG.")
        if st.button("Go to New ECG Analysis", type="primary"):
            st.session_state["nav"] = "New ECG Analysis"
            st.rerun()
    else:
        probs = res["probabilities"]
        thresholds = res["thresholds"]
        classes = res["classifications"]
        desc = res["target_descriptions"]
        positive_count = sum(1 for c in classes.values() if c)

        # 1. SUMMARY CARDS
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        with sc1:
            m_label = "5-Model Ensemble" if res["model_type"] == "ensemble" else res.get("checkpoint_file", "CNN-S3")
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-eyebrow'>Selected Architecture</div>
                <div class='metric-value' style='font-size:1.15rem;'>{m_label}</div>
                <div class='metric-subtitle'>Device: {res['device'].upper()}</div>
            </div>
            """, unsafe_allow_html=True)
        with sc2:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-eyebrow'>Analysis Timestamp</div>
                <div class='metric-value' style='font-size:1.15rem; font-family:"JetBrains Mono", monospace;'>{res.get('timestamp', 'Recent')}</div>
                <div class='metric-subtitle'>UTC Synchronized</div>
            </div>
            """, unsafe_allow_html=True)
        with sc3:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-eyebrow'>Waveform Validation</div>
                <div class='metric-value' style='font-size:1.15rem; color:#0F766E;'>Verified Pass</div>
                <div class='metric-subtitle'>12L × 2500 @ 250 Hz</div>
            </div>
            """, unsafe_allow_html=True)
        with sc4:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-eyebrow'>Target Outputs</div>
                <div class='metric-value'>{res.get('outputs_returned', 6)} Phenotypes</div>
                <div class='metric-subtitle'>Sigmoid Probabilities</div>
            </div>
            """, unsafe_allow_html=True)
        with sc5:
            shd_flag = classes.get("Any_SHD", False)
            shd_color = "#DC2626" if shd_flag else "#0F766E"
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-eyebrow'>Threshold Findings</div>
                <div class='metric-value' style='color:{shd_color};'>{positive_count} of 6 Flagged</div>
                <div class='metric-subtitle'>Any SHD: {'Positive' if shd_flag else 'Negative'}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 2. SIX-TARGET PROBABILITY CHART (0-100% SCALE)
        st.markdown("""
        <div class='surface-header'>1. Predicted Probability vs. Validation Decision Threshold</div>
        <div class='surface-subheader'>Horizontal probability bars with distinct vertical decision threshold pins on a 0–100% scale.</div>
        """, unsafe_allow_html=True)
        fig_prob = create_shd_probability_chart(res)
        st.plotly_chart(fig_prob, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 3. THRESHOLD COMPARISON & RESEARCH CLASSIFICATION TABLE
        st.markdown("""
        <div class='surface-header'>2. Condition Breakdown & Research Classifications</div>
        <div class='surface-subheader'>Tabular audit of model probabilities, operating thresholds, and classification margins.</div>
        """, unsafe_allow_html=True)
        
        table_rows = []
        for lbl in EXPECTED_LABELS:
            p = probs[lbl]
            t = thresholds[lbl]
            c = classes[lbl]
            diff = (p - t) * 100.0
            table_rows.append({
                "Target Short Name": lbl,
                "Phenotype Description": desc.get(lbl, ""),
                "Predicted Probability": f"{p * 100.0:.1f}%",
                "Decision Threshold": f"{t * 100.0:.1f}%",
                "Research Classification": "EXCEEDS THRESHOLD (Positive)" if c else "BELOW THRESHOLD (Negative)",
                "Margin (p - Threshold)": f"{'+' if diff >= 0 else ''}{diff:.1f}%"
            })
        
        df_results = pd.DataFrame(table_rows)
        st.dataframe(df_results, use_container_width=True, hide_index=True)

        st.markdown("""
        <div class='editorial-callout'>
            <b>Academic Methodological Note on Operating Thresholds:</b><br>
            Decision thresholds were derived exclusively from the independent validation cohort (N=4,626) by maximizing 
            Youden's J statistic (\(J = \\text{Sensitivity} + \\text{Specificity} - 1\)). These thresholds represent experimental 
            operating points designed to balance screening sensitivity and specificity; they are <b>NOT clinical diagnostic cutoffs</b>.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 4. INTERACTIVE 12-LEAD ECG VIEWER (POST-INFERENCE)
        with st.expander("🔍 Inspect Analyzed Waveform (Interactive 12-Lead Instrument)", expanded=False):
            if st.session_state["ecg_waveform"] is not None:
                lead_inspect = st.selectbox(
                    "Lead Inspection Mode",
                    [
                        "Lead II (Rhythm)", "Lead I", "Lead III", "Lead aVR", "Lead aVL", "Lead aVF",
                        "Lead V1", "Lead V2", "Lead V3", "Lead V4", "Lead V5", "Lead V6",
                        "All 12 Leads (Grid 6x2)", "All 12 Leads (Stacked)"
                    ],
                    key="results_lead_select"
                )
                fig_post_ecg = create_ecg_preview_plot(st.session_state["ecg_waveform"], selected_lead=lead_inspect)
                st.plotly_chart(fig_post_ecg, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 5. EXPERIMENTAL EXPLAINABILITY (ECG SALIENCY ATTRIBUTION)
        st.markdown("""
        <div class='surface-header'>3. Experimental Explainability: Gradient × Input Saliency</div>
        <div class='surface-subheader'>Evaluate temporal regions of each lead that had the largest mathematical influence on the unconstrained model logit.</div>
        """, unsafe_allow_html=True)

        col_sal1, col_sal2, col_sal3 = st.columns([2, 2, 1])
        with col_sal1:
            target_to_explain = st.selectbox(
                "Select Target Phenotype to Explain",
                EXPECTED_LABELS,
                index=0,
                format_func=lambda x: f"{x} — {desc.get(x, '')}"
            )
        with col_sal2:
            saliency_lead = st.selectbox(
                "Select Lead to Inspect",
                ["Lead II (Rhythm)", "Lead I", "Lead III", "Lead aVR", "Lead aVL", "Lead aVF", "Lead V1", "Lead V2", "Lead V3", "Lead V4", "Lead V5", "Lead V6"],
                index=0
            )
        with col_sal3:
            st.markdown("<br>", unsafe_allow_html=True)
            run_saliency = st.button("⚡ Compute Saliency", use_container_width=True, type="primary")

        if run_saliency:
            try:
                with st.spinner(f"Computing Gradient × Input attribution for {target_to_explain}..."):
                    engine = get_inference_engine(base_dir=ROOT_DIR)
                    sal_data = engine.explain_ecg_saliency(
                        st.session_state["ecg_waveform"],
                        st.session_state["clinical_inputs"],
                        target_label=target_to_explain
                    )
                    st.session_state["saliency_result"] = sal_data
            except Exception as e:
                st.error(f"Saliency computation failed: {e}")

        if st.session_state["saliency_result"] is not None:
            sal_data = st.session_state["saliency_result"]
            fig_sal = create_saliency_plot(sal_data, selected_lead=saliency_lead, percentile_threshold=90.0)
            st.plotly_chart(fig_sal, use_container_width=True)

        st.markdown("""
        <div class='editorial-callout' style='border-left-color:#D97706; background-color:#FEFDF9;'>
            <b>Attribution Scope & Clinical Limitation:</b><br>
            Gradient × Input saliency shows temporal segments with high gradient sensitivity. This represents 
            a mathematical indication of model sensitivity, <b>NOT an electrophysiologically confirmed pathology 
            or causal clinical explanation</b>.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 6. EXPORT RESEARCH REPORTS (PDF & CSV)
        st.markdown("""
        <div class='surface-header'>4. Export Research Documentation</div>
        <div class='surface-subheader'>Download publication-grade, non-identifying reports for academic record-keeping and auditability.</div>
        """, unsafe_allow_html=True)

        if not st.session_state.get("record_ref"):
            st.session_state["record_ref"] = generate_record_reference()

        current_ref = st.session_state["record_ref"]

        col_exp1, col_exp2 = st.columns(2)
        with col_exp1:
            try:
                pdf_bytes = generate_pdf_report(
                    res,
                    clinical_summary=st.session_state.get("clinical_inputs"),
                    record_ref=current_ref
                )
                st.download_button(
                    label="📄 Download PDF Research Report",
                    data=pdf_bytes,
                    file_name=f"EchoNext_Report_{current_ref}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Failed to generate PDF: {e}")

        with col_exp2:
            try:
                csv_text = generate_csv_report(res, record_ref=current_ref)
                st.download_button(
                    label="📊 Download CSV Predictions & Thresholds",
                    data=csv_text,
                    file_name=f"EchoNext_Predictions_{current_ref}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Failed to generate CSV: {e}")

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Start Another Analysis"):
            st.session_state["record_ref"] = None
            st.session_state["nav"] = "New ECG Analysis"
            st.rerun()


# ==============================================================================
# SECTION 4: MODEL INFORMATION & RESEARCH BENCHMARKS
# ==============================================================================
elif st.session_state["nav"] == "Model Information":
    st.markdown(f"""
    <div class='disclaimer-banner'>
        <div class='disclaimer-badge'>[ INVESTIGATIONAL PROTOCOL · RESEARCH USE ONLY ]</div>
        <div class='disclaimer-text'>{DISCLAIMER_TEXT}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='editorial-eyebrow'>ARCHITECTURE & RIGOR</div>
    <div class='editorial-heading'>Neural Architecture & <span class='serif-italic'>Evaluation Benchmarks</span></div>
    <div class='editorial-subheading'>
        Verified model architectures, ablation comparisons, and held-out test evaluations from the EchoNext cohort.
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Architecture & Ablation",
        "Single vs. Ensemble",
        "Test Set Performance (N=5,442)",
        "Demographic Subgroup Fairness",
        "Training History"
    ])

    # Tab 1: Architecture & Ablation
    with tab1:
        st.markdown("### Neural Architecture: `HeartNet`")
        st.markdown("""
        `HeartNet` is a multimodal architecture fusing 12-lead ECG waveforms and tabular clinical data:
        - **ECG Encoder (`ECGCNN`):** 1D ResNet with 4 residual blocks (32 → 64 → 96 → 128 → 128 filters, kernel size 7, stride 2). Concatenates temporal average and max pooling to yield a 128-dim latent vector.
        - **Tabular Encoders:** 4 dedicated 2-layer MLPs for `demo` (dim 2), `rates` (dim 3), `intervals` (dim 4), and `setting` (dim 4).
        - **Cross-Modal Transformer Fusion:** 2-layer TransformerEncoder (4 heads, embedding dim 128) with learnable `CLS` token.
        - **Multi-Label Head:** LayerNorm → Dropout(0.2) → Linear(128, 6) producing independent logits for the 6 structural targets.
        """)
        summary_csv = RESULTS_DIR / "summary_test.csv"
        if summary_csv.exists():
            df_sum = pd.read_csv(summary_csv)
            df_sum.rename(columns={"Unnamed: 0": "model"}, inplace=True)
            st.plotly_chart(create_model_comparison_chart(df_sum.to_dict("records")), use_container_width=True)
            st.markdown("##### Ablation Benchmark Summary Table")
            st.dataframe(df_sum, use_container_width=True, hide_index=True)

    # Tab 2: Single vs Ensemble
    with tab2:
        st.markdown("### Single Best Model vs. 5-Model Ensemble")
        st.caption("Compares `multimodal_cnn_full_s3` against the 5-model arithmetic mean on held-out test data.")
        ens_vs_best_csv = RESULTS_DIR / "ensemble_vs_best.csv"
        if ens_vs_best_csv.exists():
            df_evb = pd.read_csv(ens_vs_best_csv)
            st.plotly_chart(create_ensemble_vs_best_chart(df_evb.to_dict("records")), use_container_width=True)
            st.dataframe(df_evb, use_container_width=True, hide_index=True)

    # Tab 3: Held-Out Test Set Performance
    with tab3:
        st.markdown("### Held-Out Test Cohort Evaluation (N=5,442)")
        st.caption("Target-by-target AUROC, Sensitivity, Specificity, and AUPRC evaluated on held-out test patients.")
        ens_metrics_csv = RESULTS_DIR / "ensemble_metrics.csv"
        if ens_metrics_csv.exists():
            df_em = pd.read_csv(ens_metrics_csv)
            st.plotly_chart(create_per_target_metrics_chart(df_em.to_dict("records")), use_container_width=True)
            st.dataframe(df_em, use_container_width=True, hide_index=True)

    # Tab 4: Demographic Subgroup Fairness
    with tab4:
        st.markdown("### Demographic Fairness & Subgroup Auditing")
        st.caption("Macro-AUROC evaluated across biological sex, age brackets, clinical location settings, and race/ethnicity.")
        subgroup_csv = RESULTS_DIR / "subgroup_auroc.csv"
        if subgroup_csv.exists():
            df_sub = pd.read_csv(subgroup_csv)
            st.plotly_chart(create_subgroup_fairness_chart(df_sub), use_container_width=True)
            st.dataframe(df_sub, use_container_width=True, hide_index=True)

    # Tab 5: Training History & Convergence
    with tab5:
        st.markdown("### Training Loss & Validation Macro-AUROC Progression")
        st.caption("Recorded across 12 training epochs for `multimodal_cnn_full_s3`.")
        history_json = RESULTS_DIR / "multimodal_cnn_full_s3_history.json"
        if history_json.exists():
            with open(history_json, "r", encoding="utf-8") as f:
                h_data = json.load(f)
            st.plotly_chart(create_training_history_chart(h_data), use_container_width=True)
            df_hist = pd.DataFrame(h_data)
            df_hist.rename(columns={
                "epoch": "Epoch",
                "train_loss": "Training BCE Loss",
                "val_macro_auroc": "Validation Macro-AUROC"
            }, inplace=True)
            st.dataframe(df_hist, use_container_width=True, hide_index=True)


# ==============================================================================
# SECTION 5: ABOUT THE RESEARCH
# ==============================================================================
elif st.session_state["nav"] == "About the Research":
    st.markdown(f"""
    <div class='disclaimer-banner'>
        <div class='disclaimer-badge'>[ INVESTIGATIONAL PROTOCOL · RESEARCH USE ONLY ]</div>
        <div class='disclaimer-text'>{DISCLAIMER_TEXT}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='editorial-eyebrow'>STUDY CONTEXT</div>
    <div class='editorial-heading'>About the <span class='serif-italic'>EchoNext Research Project</span></div>
    <div class='editorial-subheading'>
        Background, dataset composition, training methodology, and clinical limitations.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### Study Overview & Cohort Composition
    - **Dataset:** EchoNext (PhysioNet v1.1.1)
    - **Cohort Size:** 100,000 paired 12-lead ECG recordings and transthoracic echocardiogram (TTE) reports from Beth Israel Deaconess Medical Center.
    - **Splits:** Train (72,475), Validation (4,626), Held-Out Test (5,442), and Unpaired/No-Split (17,457).
    
    ### Methodological Rigor
    1. **Strict Train/Validation/Test Isolation:** All decision thresholds were selected exclusively on the validation set using Youden's $J = \\text{TPR} - \\text{FPR}$ statistic. No test set labels were used during threshold derivation.
    2. **Masked Multi-Label Loss:** Binary Cross-Entropy with label masking to safely ignore missing diagnosis annotations without penalizing unassessed phenotypes.
    3. **Prevalence-Based Class Weighting:** Square-root positive weighting clipped between 1.0 and 10.0 to address severe class imbalance in low-prevalence valvular conditions (e.g. Aortic Stenosis prevalence: 5.3%).
    4. **Modality Dropout (0.15):** Randomly masking tabular tokens during training to encourage the fusion network to learn rich representations from both waveforms and clinical features.

    ### Clinical Limitations & Honest Scope Notes
    - **Screening Aid, Not a Diagnostic Tool:** Designed for early risk stratification, automated triage, and prioritizing echocardiography queues, not replacing cardiologist imaging review.
    - **Single-Institution Retrospective Data:** External prospective validation across diverse populations and recording equipment is necessary before clinical translation.
    - **Label Derivation:** Ground truth targets are derived from semi-structured TTE text reports rather than raw ultrasound video frames.
    """)
