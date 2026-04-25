"""
Page 1: Data Upload — Upload CSV or use demo datasets.

Handles file upload, dataset preview, column info, target selection,
and problem type auto-detection with manual override.
"""

import streamlit as st
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_handler import load_dataset, get_preview, get_dataset_info, detect_problem_type, get_target_summary
from src.utils import get_sample_datasets

# ============================================
# Page Config
# ============================================

st.set_page_config(page_title="AutoML Studio — Data Upload", page_icon="📊", layout="wide")

from src.theme import inject_theme
inject_theme()


# ============================================
# Initialize Session State
# ============================================

for key in ["df", "df_original", "target_column", "problem_type", "dataset_info",
            "preprocessing_done", "training_done", "best_model", "df_cleaned",
            "trained_models", "comparison_df", "best_model_name", "best_metrics",
            "shap_values", "shap_computed", "eda_report", "X_train", "X_test",
            "y_train", "y_test", "selected_features", "scaler", "tuned_model",
            "tuning_done", "tuning_results", "preprocessing_metadata", "encoding_maps",
            "feature_engineering_done"]:
    if key not in st.session_state:
        st.session_state[key] = None if key not in ["preprocessing_done", "training_done", 
                                                      "shap_computed", "feature_engineering_done",
                                                      "tuning_done"] else False


# ============================================
# Page Header
# ============================================

st.markdown('<div class="section-header">📊 Data Upload & Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="section-subtitle">Upload your CSV dataset or choose a demo dataset to get started.</div>', unsafe_allow_html=True)


# ============================================
# Upload Section
# ============================================

upload_tab, demo_tab = st.tabs(["📁 Upload Your Data", "🎮 Demo Datasets"])

with upload_tab:
    st.markdown("""
    <div class="glass-card" style="text-align: center; padding: 32px;">
        <div style="
            font-size: 3.5rem; margin-bottom: 12px;
            animation: bounce 2.5s ease-in-out infinite;
            filter: drop-shadow(0 0 16px rgba(102,126,234,0.3));
        ">📁</div>
        <div style="font-size: 1.15rem; font-weight: 700; color: #E5E7EB;">
            Drag & drop your CSV file here
        </div>
        <div style="color: #6B7280; font-size: 0.85rem; margin-top: 4px;">Maximum file size: 200MB</div>
    </div>
    <style>
    @keyframes bounce {
        0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
        40% { transform: translateY(-12px); }
        60% { transform: translateY(-6px); }
    }
    </style>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload a CSV file with your dataset. The file should have headers in the first row.",
        label_visibility="collapsed",
    )
    
    if uploaded_file is not None:
        try:
            with st.spinner("🔄 Loading dataset..."):
                df = load_dataset(uploaded_file)
                st.session_state.df = df
                st.session_state.df_original = df.copy()
                # Reset downstream state
                st.session_state.preprocessing_done = False
                st.session_state.training_done = False
                st.session_state.feature_engineering_done = False
                st.session_state.tuning_done = False
                st.session_state.best_model = None
                st.session_state.shap_computed = False
            st.success(f"✅ Dataset loaded successfully! ({df.shape[0]:,} rows × {df.shape[1]} columns)")
        except ValueError as e:
            st.error(f"❌ {str(e)}")

with demo_tab:
    st.info("🎮 Try AutoML Studio with built-in datasets — no upload needed!")
    
    demo_col1, demo_col2 = st.columns(2)
    
    with demo_col1:
        st.markdown("""
        <div class="metric-card" style="min-height: 140px;">
            <div style="font-size: 2.5rem; filter: drop-shadow(0 0 12px rgba(102,126,234,0.3));">🌸</div>
            <div class="metric-label" style="margin-top: 10px; color: #C4B5FD;">Iris Dataset</div>
            <div style="color: #6B7280; font-size: 0.8rem; margin-top: 6px; line-height: 1.5;">
                Classification • 150 rows • 5 columns<br>
                Predict flower species from measurements
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Load Iris Dataset", key="load_iris", use_container_width=True):
            with st.spinner("Loading Iris dataset..."):
                datasets = get_sample_datasets()
                df = datasets["🌸 Iris (Classification)"]
                st.session_state.df = df
                st.session_state.df_original = df.copy()
                st.session_state.preprocessing_done = False
                st.session_state.training_done = False
                st.session_state.feature_engineering_done = False
            st.success("✅ Iris dataset loaded!")
            st.rerun()
    
    with demo_col2:
        st.markdown("""
        <div class="metric-card" style="min-height: 140px;">
            <div style="font-size: 2.5rem; filter: drop-shadow(0 0 12px rgba(102,126,234,0.3));">🏠</div>
            <div class="metric-label" style="margin-top: 10px; color: #C4B5FD;">California Housing</div>
            <div style="color: #6B7280; font-size: 0.8rem; margin-top: 6px; line-height: 1.5;">
                Regression • 20,640 rows • 9 columns<br>
                Predict median house values
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Load Housing Dataset", key="load_housing", use_container_width=True):
            with st.spinner("Loading California Housing dataset..."):
                datasets = get_sample_datasets()
                df = datasets["🏠 California Housing (Regression)"]
                st.session_state.df = df
                st.session_state.df_original = df.copy()
                st.session_state.preprocessing_done = False
                st.session_state.training_done = False
                st.session_state.feature_engineering_done = False
            st.success("✅ California Housing dataset loaded!")
            st.rerun()


# ============================================
# Dataset Preview & Analysis
# ============================================

if st.session_state.df is not None:
    df = st.session_state.df
    
    st.markdown("---")
    st.markdown('<div class="section-header">🔍 Dataset Overview</div>', unsafe_allow_html=True)
    
    # Quick Metrics Cards
    info = get_dataset_info(df)
    st.session_state.dataset_info = info
    
    m1, m2, m3, m4 = st.columns(4)
    
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Rows</div>
            <div class="metric-value">{info['shape'][0]:,}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Columns</div>
            <div class="metric-value">{info['shape'][1]}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with m3:
        missing_pct = round(info['total_missing'] / (info['shape'][0] * info['shape'][1]) * 100, 1) if info['shape'][0] * info['shape'][1] > 0 else 0
        badge_class = "badge-success" if missing_pct == 0 else "badge-warning"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Missing Values</div>
            <div class="metric-value">{info['total_missing']:,}</div>
            <div><span class="badge {badge_class}">{missing_pct}%</span></div>
        </div>
        """, unsafe_allow_html=True)
    
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Duplicates</div>
            <div class="metric-value">{info['duplicates']:,}</div>
            <div><span class="badge {'badge-success' if info['duplicates'] == 0 else 'badge-warning'}">
                {round(info['duplicates']/info['shape'][0]*100, 1)}%
            </span></div>
        </div>
        """, unsafe_allow_html=True)
    
    # Data Preview
    st.markdown("<br>", unsafe_allow_html=True)
    
    preview_tab, info_tab, stats_tab = st.tabs(["👀 Preview (First 10 Rows)", "📋 Column Info", "📊 Statistics"])
    
    with preview_tab:
        st.dataframe(get_preview(df, 10), use_container_width=True, height=400)
    
    with info_tab:
        col_info = pd.DataFrame({
            "Column": info["columns"],
            "Data Type": [info["dtypes"][c] for c in info["columns"]],
            "Missing": [info["missing_values"][c] for c in info["columns"]],
            "Missing %": [f"{info['missing_pct'][c]}%" for c in info["columns"]],
            "Unique Values": [df[c].nunique() for c in info["columns"]],
        })
        st.dataframe(col_info, use_container_width=True, height=400)
    
    with stats_tab:
        if info["numeric_columns"]:
            st.dataframe(df[info["numeric_columns"]].describe().round(3), use_container_width=True)
        else:
            st.info("No numeric columns found for statistical summary.")
    
    # Target Column Selection
    st.markdown("---")
    st.markdown('<div class="section-header">🎯 Target Column Selection</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Select the column you want to predict (the target/label column).</div>', unsafe_allow_html=True)
    
    target_col = st.selectbox(
        "Select Target Column",
        options=df.columns.tolist(),
        index=len(df.columns) - 1,  # Default to last column
        help="Choose the column your model should predict.",
    )
    
    if target_col:
        st.session_state.target_column = target_col
        
        # Auto-detect problem type
        detected_type = detect_problem_type(df, target_col)
        
        col_a, col_b = st.columns([2, 1])
        
        with col_a:
            target_summary = get_target_summary(df, target_col)
            
            st.markdown(f"""
            <div class="glass-card">
                <div style="font-weight: 700; font-size: 1.1rem; margin-bottom: 14px; color: #E5E7EB;">Target Analysis</div>
                <div style="color: #9CA3AF; line-height: 2;">
                    <div>📌 Column: <b style="color: #C4B5FD;">{target_col}</b></div>
                    <div>📊 Data Type: <b style="color: #C4B5FD;">{target_summary['dtype']}</b></div>
                    <div>🔢 Unique Values: <b style="color: #C4B5FD;">{target_summary['unique_values']}</b></div>
                    <div>❓ Missing: <b style="color: #C4B5FD;">{target_summary['missing']}</b></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col_b:
            # Problem type with manual override
            problem_type = st.radio(
                "Problem Type",
                options=["classification", "regression"],
                index=0 if detected_type == "classification" else 1,
                help=f"Auto-detected: **{detected_type}**. Override if needed.",
            )
            st.session_state.problem_type = problem_type
            
            if problem_type == detected_type:
                st.success(f"✅ Auto-detected: **{detected_type.title()}**")
            else:
                st.warning(f"⚠️ Overridden to **{problem_type.title()}** (auto-detected: {detected_type})")
        
        # Target Distribution Preview
        if target_summary.get("value_counts"):
            st.markdown("**Target Distribution:**")
            import plotly.express as px
            vc = pd.Series(target_summary["value_counts"])
            fig = px.bar(
                x=vc.index.astype(str), y=vc.values,
                labels={"x": target_col, "y": "Count"},
                color=vc.values,
                color_continuous_scale=["#667EEA", "#764BA2"],
            )
            fig.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)", height=300,
                showlegend=False, coloraxis_showscale=False,
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Navigation hint
    st.markdown("---")
    st.info("✅ **Data loaded!** Navigate to **🧹 Preprocessing** in the sidebar to clean your data.")

else:
    st.markdown("""
    <div class="glass-card" style="text-align: center; padding: 70px 20px;">
        <div style="
            font-size: 5rem; margin-bottom: 20px;
            filter: drop-shadow(0 0 20px rgba(102,126,234,0.3));
            animation: bounce 2.5s ease-in-out infinite;
        ">📁</div>
        <div style="font-size: 1.4rem; font-weight: 700; color: #E5E7EB; margin-bottom: 12px;">
            No dataset loaded yet
        </div>
        <div style="color: #6B7280; max-width: 400px; margin: 0 auto; line-height: 1.6;">
            Upload a CSV file or choose a demo dataset above to get started.
        </div>
    </div>
    <style>
    @keyframes bounce {
        0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
        40% { transform: translateY(-12px); }
        60% { transform: translateY(-6px); }
    }
    </style>
    """, unsafe_allow_html=True)
