"""
Page 2: Preprocessing — Automated data cleaning and feature engineering.

Provides interactive controls for missing value handling, duplicate removal,
outlier detection, categorical encoding, feature selection, and scaling.
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessing import (
    handle_missing_values, remove_duplicates, detect_outliers,
    handle_outliers, encode_categoricals, run_preprocessing_pipeline,
)
from src.feature_engineering import prepare_features, select_features_correlation, select_features_importance
from src.visualization import plot_box_plots, plot_correlation_heatmap
from src.data_handler import get_dataset_info

# ============================================
# Page Config
# ============================================

st.set_page_config(page_title="AutoML Studio — Preprocessing", page_icon="🧹", layout="wide")

from src.theme import inject_theme
inject_theme()

# Init session state
for key in ["df", "df_original", "df_cleaned", "target_column", "problem_type",
            "preprocessing_done", "preprocessing_metadata", "encoding_maps",
            "feature_engineering_done", "X_train", "X_test", "y_train", "y_test",
            "selected_features", "scaler", "training_done", "best_model",
            "trained_models", "comparison_df", "best_model_name", "best_metrics",
            "shap_values", "shap_computed", "tuning_done", "tuning_results", "tuned_model"]:
    if key not in st.session_state:
        st.session_state[key] = None if key not in ["preprocessing_done", "training_done",
                                                      "shap_computed", "feature_engineering_done",
                                                      "tuning_done"] else False


# ============================================
# Check Prerequisites
# ============================================

st.markdown('<div class="section-header">🧹 Data Preprocessing & Feature Engineering</div>', unsafe_allow_html=True)

if st.session_state.df is None:
    st.warning("⚠️ Please upload a dataset first on the **📊 Data Upload** page.")
    st.stop()

if st.session_state.target_column is None:
    st.warning("⚠️ Please select a target column on the **📊 Data Upload** page.")
    st.stop()

df = st.session_state.df.copy()
target = st.session_state.target_column
problem_type = st.session_state.problem_type

st.markdown(f"""
<div class="glass-card" style="padding: 18px;">
    <span style="color: #6B7280;">Working with:</span> 
    <b style="color: #C4B5FD;">{df.shape[0]:,}</b> rows × <b style="color: #C4B5FD;">{df.shape[1]}</b> columns | 
    Target: <b style="color: #C4B5FD;">{target}</b> | 
    Type: <b style="color: #C4B5FD;">{problem_type.title()}</b>
</div>
""", unsafe_allow_html=True)


# ============================================
# Preprocessing Controls
# ============================================

st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🧹 Data Cleaning", "⚙️ Feature Engineering", "📊 Before vs After"])

with tab1:
    st.markdown("### Configure Cleaning Steps")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Missing Values**")
        handle_missing = st.checkbox("Handle missing values", value=True)
        if handle_missing:
            numeric_strategy = st.selectbox(
                "Numeric strategy",
                ["mean", "median", "zero"],
                help="How to fill missing numeric values",
            )
            categorical_strategy = st.selectbox(
                "Categorical strategy",
                ["mode", "unknown"],
                help="How to fill missing categorical values",
            )
        else:
            numeric_strategy = "mean"
            categorical_strategy = "mode"
        
        st.markdown("**Duplicates**")
        remove_dupes = st.checkbox("Remove duplicate rows", value=True)
    
    with col2:
        st.markdown("**Outlier Handling**")
        handle_outliers_flag = st.checkbox("Handle outliers", value=False)
        if handle_outliers_flag:
            outlier_method = st.selectbox("Detection method", ["iqr", "zscore"])
            outlier_action = st.selectbox("Action", ["clip", "remove"])
        else:
            outlier_method = "iqr"
            outlier_action = "clip"
        
        st.markdown("**Categorical Encoding**")
        encode_cats = st.checkbox("Encode categorical variables", value=True)
        if encode_cats:
            encoding_method = st.selectbox(
                "Encoding method",
                ["label", "onehot"],
                help="Label Encoding (ordinal) or One-Hot Encoding (binary columns)",
            )
        else:
            encoding_method = "label"
    
    # Outlier Preview
    if handle_outliers_flag:
        with st.expander("👁️ Preview Outliers", expanded=False):
            outlier_info = detect_outliers(df, method=outlier_method)
            if outlier_info:
                outlier_summary = pd.DataFrame([
                    {"Column": col, "Outliers": info["count"], 
                     "Percentage": f"{info['percentage']}%",
                     "Lower Bound": f"{info['lower_bound']:.2f}",
                     "Upper Bound": f"{info['upper_bound']:.2f}"}
                    for col, info in outlier_info.items()
                ])
                st.dataframe(outlier_summary, use_container_width=True)
                
                # Box plots
                outlier_cols = list(outlier_info.keys())[:8]
                if outlier_cols:
                    fig = plot_box_plots(df, outlier_cols, "Outlier Distribution")
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("No outliers detected!")
    
    # Run Preprocessing
    st.markdown("---")
    
    if st.button("🚀 Run Preprocessing Pipeline", use_container_width=True, type="primary"):
        with st.spinner("🔄 Running preprocessing pipeline..."):
            progress = st.progress(0)
            status = st.empty()
            
            status.text("Step 1/4: Handling missing values...")
            progress.progress(25)
            
            cleaned_df, metadata = run_preprocessing_pipeline(
                df=df,
                target_column=target,
                handle_missing=handle_missing,
                numeric_strategy=numeric_strategy,
                categorical_strategy=categorical_strategy,
                remove_dupes=remove_dupes,
                handle_outliers_flag=handle_outliers_flag,
                outlier_method=outlier_method,
                outlier_action=outlier_action,
                encode_cats=encode_cats,
                encoding_method=encoding_method,
            )
            
            progress.progress(100)
            status.text("✅ Preprocessing complete!")
            
            st.session_state.df_cleaned = cleaned_df
            st.session_state.preprocessing_done = True
            st.session_state.preprocessing_metadata = metadata
            # Reset downstream
            st.session_state.training_done = False
            st.session_state.feature_engineering_done = False
            st.session_state.best_model = None
        
        st.success(f"""
        ✅ **Preprocessing Complete!**
        - Shape: {metadata['original_shape']} → {metadata['final_shape']}
        - Steps applied: {', '.join(metadata['steps_applied'])}
        - Duplicates removed: {metadata.get('duplicates_removed', 0)}
        """)


with tab2:
    st.markdown("### Feature Engineering")
    
    if not st.session_state.preprocessing_done:
        st.info("⚡ Run the preprocessing pipeline first (Data Cleaning tab).")
        st.stop()
    
    cleaned_df = st.session_state.df_cleaned
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Feature Selection Method**")
        selection_method = st.selectbox(
            "Method",
            ["importance", "correlation", "none"],
            help="How to select the most important features",
        )
        
        if selection_method == "correlation":
            corr_threshold = st.slider("Correlation threshold", 0.0, 1.0, 0.05, 0.01)
        else:
            corr_threshold = 0.05
        
        top_k = st.number_input(
            "Max features (0 = auto)",
            min_value=0, max_value=100, value=0,
            help="Limit the number of features (0 = automatic selection)",
        )
        top_k = top_k if top_k > 0 else None
    
    with col2:
        st.markdown("**Feature Scaling**")
        scale_method = st.selectbox(
            "Scaling method",
            ["none", "standard", "minmax"],
            help="Standard (z-score) or MinMax (0-1) scaling",
        )
        
        test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
    
    if st.button("⚙️ Run Feature Engineering & Split Data", use_container_width=True, type="primary"):
        with st.spinner("🔄 Preparing features..."):
            from src.model_trainer import split_data
            
            X, y, feat_metadata = prepare_features(
                cleaned_df, target, problem_type,
                selection_method=selection_method,
                correlation_threshold=corr_threshold,
                top_k_features=top_k,
                scale_method=scale_method if scale_method != "none" else None,
            )
            
            X_train, X_test, y_train, y_test = split_data(
                X, y, test_size=test_size, problem_type=problem_type,
            )
            
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
            st.session_state.selected_features = feat_metadata.get("selected_features", X.columns.tolist())
            st.session_state.scaler = feat_metadata.get("scaler")
            st.session_state.feature_engineering_done = True
            st.session_state.training_done = False
            st.session_state.best_model = None
        
        st.success(f"""
        ✅ **Feature Engineering Complete!**
        - Selected features: {len(st.session_state.selected_features)}
        - Train set: {len(X_train):,} samples
        - Test set: {len(X_test):,} samples  
        - Scaling: {scale_method}
        """)
        
        # Show selected features
        with st.expander("📋 Selected Features", expanded=True):
            st.write(st.session_state.selected_features)
        
        # Show feature importance or correlation
        if "importance_info" in feat_metadata:
            with st.expander("📊 Feature Importance Scores"):
                st.dataframe(feat_metadata["importance_info"], use_container_width=True)
        
        if "correlation_info" in feat_metadata and not feat_metadata["correlation_info"].empty:
            with st.expander("📊 Feature Correlations"):
                st.dataframe(feat_metadata["correlation_info"], use_container_width=True)


with tab3:
    if st.session_state.preprocessing_done and st.session_state.df_cleaned is not None:
        st.markdown("### Before vs After Comparison")
        
        original = st.session_state.df_original
        cleaned = st.session_state.df_cleaned
        
        bc1, bc2 = st.columns(2)
        
        with bc1:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Before</div>
                <div class="metric-value">{} × {}</div>
                <div style="color: #6B7280; font-size: 0.8rem; margin-top: 4px;">
                    Missing: {} | Duplicates: {}
                </div>
            </div>
            """.format(
                original.shape[0], original.shape[1],
                original.isnull().sum().sum(),
                original.duplicated().sum(),
            ), unsafe_allow_html=True)
        
        with bc2:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-label">After</div>
                <div class="metric-value">{} × {}</div>
                <div style="color: #6B7280; font-size: 0.8rem; margin-top: 4px;">
                    Missing: {} | Duplicates: {}
                </div>
            </div>
            """.format(
                cleaned.shape[0], cleaned.shape[1],
                cleaned.isnull().sum().sum(),
                cleaned.duplicated().sum(),
            ), unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Cleaned Dataset Preview:**")
        st.dataframe(cleaned.head(10), use_container_width=True)
    else:
        st.info("Run preprocessing to see the comparison.")


# Navigation
if st.session_state.feature_engineering_done:
    st.markdown("---")
    st.info("✅ **Data is ready!** Navigate to **🤖 Model Training** in the sidebar to train models.")
