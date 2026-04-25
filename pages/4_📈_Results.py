"""
Page 4: Results — Visualization dashboard, EDA report, and SHAP explainability.

Displays interactive charts: correlation heatmap, feature importance,
confusion matrix / prediction vs actual, SHAP explanations, and auto-EDA.
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.visualization import (
    plot_correlation_heatmap, plot_feature_importance,
    plot_prediction_vs_actual, plot_confusion_matrix,
    plot_residuals, plot_roc_curve, plot_model_comparison,
)
from src.explainability import compute_shap_values, plot_shap_summary, plot_shap_waterfall, get_feature_contributions
from src.eda_report import generate_eda_report
from src.evaluation import get_predictions

# ============================================
# Page Config
# ============================================

st.set_page_config(page_title="AutoML Studio — Results", page_icon="📈", layout="wide")

from src.theme import inject_theme
inject_theme()

# Init session state
for key in ["df", "df_original", "df_cleaned", "target_column", "problem_type",
            "preprocessing_done", "feature_engineering_done", "training_done",
            "X_train", "X_test", "y_train", "y_test", "selected_features",
            "trained_models", "comparison_df", "best_model_name", "best_model",
            "best_metrics", "shap_values", "shap_computed", "eda_report",
            "tuning_done", "tuning_results", "tuned_model"]:
    if key not in st.session_state:
        st.session_state[key] = None if key not in ["preprocessing_done", "training_done",
                                                      "feature_engineering_done", "shap_computed",
                                                      "tuning_done"] else False


# ============================================
# Prerequisites
# ============================================

st.markdown('<div class="section-header">📈 Results & Visualization Dashboard</div>', unsafe_allow_html=True)

if not st.session_state.training_done:
    st.warning("⚠️ Please complete **model training** first on the **🤖 Model Training** page.")
    st.stop()


# ============================================
# Dashboard Tabs
# ============================================

eda_tab, viz_tab, shap_tab = st.tabs(["📊 Auto EDA Report", "📈 Model Visualizations", "🧠 SHAP Explainability"])


# ============================================
# Tab 1: Auto EDA Report
# ============================================

with eda_tab:
    st.markdown("### 📊 Automated Exploratory Data Analysis")
    
    if st.button("🔄 Generate EDA Report", use_container_width=True, key="gen_eda"):
        with st.spinner("🔄 Generating EDA report... This may take a moment."):
            df_for_eda = st.session_state.df_original if st.session_state.df_original is not None else st.session_state.df
            report = generate_eda_report(df_for_eda)
            st.session_state.eda_report = report
    
    if st.session_state.eda_report is not None:
        report = st.session_state.eda_report
        
        # Summary cards
        summary = report["summary"]
        s1, s2, s3, s4 = st.columns(4)
        
        with s1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Rows</div>
                <div class="metric-value">{summary['rows']:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with s2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Features</div>
                <div class="metric-value">{summary['columns']}</div>
                <div style="color:#6B7280;font-size:0.8rem;">{summary['numeric_features']} num / {summary['categorical_features']} cat</div>
            </div>
            """, unsafe_allow_html=True)
        with s3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Missing %</div>
                <div class="metric-value">{summary['missing_pct']}%</div>
                <div style="color:#6B7280;font-size:0.8rem;">{summary['columns_with_missing']} columns affected</div>
            </div>
            """, unsafe_allow_html=True)
        with s4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Memory</div>
                <div class="metric-value">{summary['memory_mb']} MB</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Statistical Summary
        with st.expander("📊 Statistical Summary", expanded=False):
            st.dataframe(report["stats"], use_container_width=True)
        
        # Figures
        for title, fig in report["figures"]:
            st.markdown(f"#### {title}")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Click the button above to generate an automated EDA report.")


# ============================================
# Tab 2: Model Visualizations
# ============================================

with viz_tab:
    st.markdown("### 📈 Model Performance Visualizations")
    
    problem_type = st.session_state.problem_type
    best_model = st.session_state.best_model
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test
    
    # Model comparison chart
    st.markdown("#### 📊 Model Comparison")
    fig_comp = plot_model_comparison(
        st.session_state.comparison_df, problem_type,
        "Model Performance Comparison",
    )
    st.plotly_chart(fig_comp, use_container_width=True)
    
    st.markdown("---")
    
    vis_col1, vis_col2 = st.columns(2)
    
    with vis_col1:
        # Feature Importance
        st.markdown("#### 🏆 Feature Importance")
        features = st.session_state.selected_features
        if features:
            fig_imp = plot_feature_importance(best_model, features)
            if fig_imp.data:
                st.plotly_chart(fig_imp, use_container_width=True)
            else:
                st.info("Feature importance not available for this model type.")
    
    with vis_col2:
        # Correlation Heatmap
        st.markdown("#### 🔥 Correlation Heatmap")
        if st.session_state.df_cleaned is not None:
            fig_corr = plot_correlation_heatmap(st.session_state.df_cleaned)
            st.plotly_chart(fig_corr, use_container_width=True)
    
    st.markdown("---")
    
    # Problem-type specific visualizations
    y_pred = get_predictions(best_model, X_test)
    
    if problem_type == "classification":
        c1, c2 = st.columns(2)
        
        with c1:
            st.markdown("#### 🎯 Confusion Matrix")
            fig_cm = plot_confusion_matrix(y_test, y_pred)
            st.plotly_chart(fig_cm, use_container_width=True)
        
        with c2:
            st.markdown("#### 📉 ROC Curve")
            fig_roc = plot_roc_curve(best_model, X_test, y_test)
            if fig_roc.data:
                st.plotly_chart(fig_roc, use_container_width=True)
            else:
                st.info("ROC curve not available for this model configuration.")
    
    else:  # regression
        c1, c2 = st.columns(2)
        
        with c1:
            st.markdown("#### 🎯 Prediction vs Actual")
            fig_pva = plot_prediction_vs_actual(y_test, y_pred)
            st.plotly_chart(fig_pva, use_container_width=True)
        
        with c2:
            st.markdown("#### 📊 Residual Distribution")
            fig_res = plot_residuals(y_test, y_pred)
            st.plotly_chart(fig_res, use_container_width=True)


# ============================================
# Tab 3: SHAP Explainability
# ============================================

with shap_tab:
    st.markdown("### 🧠 SHAP — Model Explainability")
    
    st.markdown("""
    <div class="glass-card" style="padding: 18px;">
        <div style="color: #9CA3AF; line-height: 1.7;">
            <b style="color: #C4B5FD;">SHAP (SHapley Additive exPlanations)</b> breaks down each prediction 
            to show which features pushed the prediction higher or lower. 
            This helps you understand <i>why</i> the model makes certain decisions.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("🧠 Compute SHAP Values", use_container_width=True, key="compute_shap"):
        with st.spinner("🔄 Computing SHAP values... This may take 1-2 minutes for large datasets."):
            try:
                shap_values, explainer = compute_shap_values(
                    st.session_state.best_model,
                    st.session_state.X_test,
                    max_samples=200,
                )
                st.session_state.shap_values = shap_values
                st.session_state.shap_computed = True
                st.success("✅ SHAP values computed successfully!")
            except Exception as e:
                st.error(f"❌ SHAP computation failed: {str(e)}")
                st.info("💡 Tip: SHAP works best with tree-based models (Random Forest, XGBoost, Decision Tree).")
    
    if st.session_state.shap_computed and st.session_state.shap_values is not None:
        shap_values = st.session_state.shap_values
        X_test = st.session_state.X_test
        
        # Global SHAP Summary
        st.markdown("#### 🌍 Global Feature Importance (SHAP)")
        fig_shap = plot_shap_summary(shap_values, X_test)
        st.plotly_chart(fig_shap, use_container_width=True)
        
        st.markdown("---")
        
        # Individual Prediction Explanation
        st.markdown("#### 🔍 Individual Prediction Explanation")
        
        max_idx = min(len(X_test) - 1, 199)
        selected_idx = st.slider(
            "Select sample index to explain",
            0, max_idx, 0,
            help="Choose a specific test sample to see its SHAP breakdown",
        )
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig_waterfall = plot_shap_waterfall(shap_values, idx=selected_idx)
            st.plotly_chart(fig_waterfall, use_container_width=True)
        
        with col2:
            st.markdown("**Feature Contributions:**")
            feature_names = X_test.columns.tolist()
            contrib_df = get_feature_contributions(shap_values, feature_names, idx=selected_idx)
            st.dataframe(
                contrib_df.head(15),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "SHAP Value": st.column_config.NumberColumn(format="%.4f"),
                    "Absolute Value": st.column_config.NumberColumn(format="%.4f"),
                },
            )
    elif not st.session_state.shap_computed:
        st.info("👆 Click the button above to compute SHAP values for your best model.")


# Navigation
st.markdown("---")
st.info("✅ **Analysis complete!** Navigate to **🎯 Prediction** to make predictions and export your model.")
