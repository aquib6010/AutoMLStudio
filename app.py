"""
AutoML Web Application — Main Entry Point

A production-ready AutoML system that allows non-technical users to
upload data, automatically clean it, train multiple ML models, compare
results, explain predictions with SHAP, and download the best model.

Author: AutoML Team
"""

import streamlit as st
import os
import sys

# Ensure src module is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ============================================
# Page Configuration (MUST be first st call)
# ============================================

st.set_page_config(
    page_title="AutoML Studio",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "# AutoML Studio\nA production-ready automated machine learning platform.",
    },
)


# ============================================
# Inject Premium Theme
# ============================================

from src.theme import inject_theme
inject_theme()


# ============================================
# Session State Initialization
# ============================================

def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        # Data
        "df": None,
        "df_original": None,
        "df_cleaned": None,
        "target_column": None,
        "problem_type": None,
        "dataset_info": None,
        
        # Preprocessing
        "preprocessing_done": False,
        "preprocessing_metadata": None,
        "encoding_maps": None,
        
        # Feature Engineering
        "feature_engineering_done": False,
        "X_train": None,
        "X_test": None,
        "y_train": None,
        "y_test": None,
        "selected_features": None,
        "scaler": None,
        
        # Models
        "trained_models": None,
        "comparison_df": None,
        "best_model_name": None,
        "best_model": None,
        "best_metrics": None,
        "training_done": False,
        
        # Tuning
        "tuning_done": False,
        "tuning_results": None,
        "tuned_model": None,
        
        # SHAP
        "shap_values": None,
        "shap_computed": False,
        
        # EDA
        "eda_report": None,
        
        # App state
        "current_step": 1,
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ============================================
# Sidebar — Navigation & Status
# ============================================

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; margin-bottom: 24px; padding: 20px 0;">
        <div style="
            font-size: 3rem;
            animation: heroShimmer 3s ease-in-out infinite;
            filter: drop-shadow(0 0 20px rgba(102,126,234,0.4));
        ">🚀</div>
        <div style="
            font-size: 1.4rem; font-weight: 800; 
            background: linear-gradient(135deg, #667EEA, #A78BFA, #764BA2);
            background-size: 200% 200%;
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            background-clip: text;
            animation: shimmerText 3s ease-in-out infinite;
            letter-spacing: -0.5px;
        ">
            AutoML Studio
        </div>
        <div style="color: #6B7280; font-size: 0.75rem; letter-spacing: 2px; text-transform: uppercase; margin-top: 4px;">
            Production-Ready ML Pipeline
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Pipeline Status Tracker
    st.markdown("### 📋 Pipeline Status")
    
    steps = {
        "📊 Data Upload": st.session_state.df is not None,
        "🧹 Preprocessing": st.session_state.preprocessing_done,
        "🤖 Model Training": st.session_state.training_done,
        "📈 Results & Viz": st.session_state.training_done,
        "🎯 Prediction": st.session_state.best_model is not None,
    }
    
    for i, (step_name, completed) in enumerate(steps.items()):
        icon = "✅" if completed else "⬜"
        glow = "text-shadow: 0 0 8px rgba(0,212,170,0.5);" if completed else ""
        st.markdown(
            f'<div style="padding: 6px 0; transition: all 0.3s; {glow}">{icon} {step_name}</div>',
            unsafe_allow_html=True,
        )
    
    st.markdown("---")
    
    # Dataset info summary (if loaded)
    if st.session_state.df is not None:
        st.markdown("### 📊 Dataset Summary")
        df = st.session_state.df
        st.markdown(f"""
        <div class="glass-card" style="padding: 14px;">
            <div style="font-size: 0.85rem; color: #9CA3AF;">
                <div style="margin: 4px 0;">📏 <b>{df.shape[0]:,}</b> rows × <b>{df.shape[1]}</b> columns</div>
                <div style="margin: 4px 0;">🎯 Target: <b>{st.session_state.target_column or 'Not set'}</b></div>
                <div style="margin: 4px 0;">📋 Type: <span class="badge badge-info">{st.session_state.problem_type or 'N/A'}</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#4B5563; font-size:0.7rem; letter-spacing: 1px;'>"
        "Built with ❤️ using Streamlit<br>v1.0.0</div>",
        unsafe_allow_html=True,
    )


# ============================================
# Main Page — Landing / Home
# ============================================

st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🚀 AutoML Studio</div>
    <div class="hero-subtitle">
        Upload your data. Train models automatically. Get predictions instantly.<br>
        No coding required — powered by advanced machine learning.
    </div>
    <div style="margin-top: 28px; position: relative; z-index: 1;">
        <div style="
            display: inline-block;
            padding: 10px 32px;
            background: linear-gradient(135deg, rgba(102,126,234,0.15), rgba(118,75,162,0.1));
            border: 1px solid rgba(102,126,234,0.3);
            border-radius: 30px;
            color: #9CA3AF;
            font-size: 0.85rem;
            animation: fadeUp 1s 0.8s ease forwards;
            opacity: 0;
        ">
            ✨ Navigate to <b style="color: #A78BFA;">📊 Data Upload</b> in the sidebar to begin
        </div>
    </div>
    <div style="
        margin-top: 24px;
        position: relative; z-index: 1;
        animation: fadeUp 1.2s 1.2s ease forwards;
        opacity: 0;
    ">
        <span style="font-size: 1.5rem; animation: bounce 2s infinite; display: inline-block;">↓</span>
    </div>
</div>

<style>
@keyframes bounce {
    0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
    40% { transform: translateY(-10px); }
    60% { transform: translateY(-5px); }
}
</style>
""", unsafe_allow_html=True)


# Feature Cards
col1, col2, col3, col4 = st.columns(4)

features = [
    ("📊", "Smart Analysis", "Auto-detect data types, missing values & outliers", "0.15s"),
    ("🤖", "Multi-Model Training", "Train 4+ models simultaneously with auto-tuning", "0.3s"),
    ("🧠", "Explainable AI", "SHAP-powered explanations for every prediction", "0.45s"),
    ("💾", "Export & Deploy", "Download trained models as .pkl files", "0.6s"),
]

for col, (icon, title, desc, delay) in zip([col1, col2, col3, col4], features):
    with col:
        st.markdown(f"""
        <div class="metric-card" style="
            animation-delay: {delay};
            cursor: default;
            min-height: 160px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        ">
            <div style="
                font-size: 2.5rem;
                margin-bottom: 8px;
                filter: drop-shadow(0 0 12px rgba(102,126,234,0.3));
            ">{icon}</div>
            <div class="metric-label" style="margin-top: 10px; color: #C4B5FD;">{title}</div>
            <div style="color: #6B7280; font-size: 0.8rem; margin-top: 6px; line-height: 1.5;">
                {desc}
            </div>
        </div>
        """, unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)

# Getting Started
st.markdown("""
<div class="glass-card" style="animation-delay: 0.3s;">
    <div class="section-header">🏁 Getting Started</div>
    <div class="section-subtitle">Follow these steps to build your ML model</div>
""", unsafe_allow_html=True)

steps_data = [
    ("1️⃣", "Upload Data", "Upload your CSV file or use a demo dataset", "📊 Data Upload"),
    ("2️⃣", "Preprocess", "Clean, encode, and engineer features automatically", "🧹 Preprocessing"),
    ("3️⃣", "Train Models", "Train multiple models and compare performance", "🤖 Model Training"),
    ("4️⃣", "Analyze Results", "View visualizations, SHAP explanations & metrics", "📈 Results"),
    ("5️⃣", "Predict & Export", "Make predictions and download the model", "🎯 Prediction"),
]

for num, title, desc, nav in steps_data:
    st.markdown(f"""
    <div class="pipeline-step">
        <div style="font-size: 1.3rem; min-width: 32px;">{num}</div>
        <div style="flex: 1;">
            <strong style="color: #E5E7EB;">{title}</strong> — {desc}<br>
            <span style="color: #6B7280; font-size: 0.85rem;">Navigate to "{nav}" in the sidebar</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
