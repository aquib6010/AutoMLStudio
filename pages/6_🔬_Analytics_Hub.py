"""
Page 6: Analytics Hub — SQL Dashboard, Business Summary, Data Profiling & Pipeline Configs.

Integrates SQLite database for experiment tracking, statistical profiling,
auto-generated business summaries, and reproducible pipeline configurations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.database import (
    get_all_experiments, get_experiment_stats, get_all_predictions,
    get_prediction_stats, get_all_datasets, get_all_pipeline_configs,
    get_pipeline_config, save_pipeline_config, run_custom_query,
)
from src.data_profiling import (
    generate_profiling_report, normality_tests, chi_squared_test,
    correlation_significance_test, compute_data_quality_score,
)
from src.business_summary import generate_business_summary, format_summary_for_display

# ============================================
# Page Config
# ============================================

st.set_page_config(page_title="AutoML Studio — Analytics Hub", page_icon="🔬", layout="wide")

from src.theme import inject_theme
inject_theme()

# Init session state
for key in ["df", "df_original", "df_cleaned", "target_column", "problem_type",
            "preprocessing_done", "feature_engineering_done", "training_done",
            "X_train", "X_test", "y_train", "y_test", "selected_features",
            "trained_models", "comparison_df", "best_model_name", "best_model",
            "best_metrics", "shap_values", "shap_computed", "dataset_info",
            "preprocessing_metadata"]:
    if key not in st.session_state:
        st.session_state[key] = None if key not in ["preprocessing_done", "training_done",
                                                      "feature_engineering_done", "shap_computed"] else False


# ============================================
# Page Header
# ============================================

st.markdown('<div class="section-header">🔬 Analytics Hub</div>', unsafe_allow_html=True)
st.markdown('<div style="color: #9CA3AF; margin-bottom: 20px;">SQL Dashboard • Data Profiling • Business Summary • Pipeline Manager</div>', unsafe_allow_html=True)


# ============================================
# Tabs
# ============================================

sql_tab, profiling_tab, summary_tab, pipeline_tab = st.tabs([
    "🗄️ SQL Dashboard", 
    "📊 Statistical Profiling", 
    "📝 Business Summary",
    "🔧 Pipeline Manager",
])


# ============================================
# Tab 1: SQL Dashboard
# ============================================

with sql_tab:
    st.markdown("### 🗄️ SQL Database Dashboard")
    st.markdown("""
    <div class="glass-card" style="padding: 16px;">
        <div style="color: #9CA3AF;">
            All experiments, predictions, and pipeline configurations are stored in a 
            <b>SQLite database</b>. Explore the data below or write custom SQL queries.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Stats Overview
    try:
        exp_stats = get_experiment_stats()
        pred_stats = get_prediction_stats()
        
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Experiments</div>
                <div class="metric-value">{exp_stats['total_experiments']}</div>
            </div>
            """, unsafe_allow_html=True)
        with s2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Predictions</div>
                <div class="metric-value">{pred_stats['total_predictions']}</div>
            </div>
            """, unsafe_allow_html=True)
        with s3:
            clf_count = exp_stats['type_counts'].get('classification', 0)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Classification Runs</div>
                <div class="metric-value">{clf_count}</div>
            </div>
            """, unsafe_allow_html=True)
        with s4:
            reg_count = exp_stats['type_counts'].get('regression', 0)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Regression Runs</div>
                <div class="metric-value">{reg_count}</div>
            </div>
            """, unsafe_allow_html=True)
    except Exception:
        st.info("No data in the database yet. Train some models to populate the dashboard!")
    
    st.markdown("---")
    
    # Model Performance Leaderboard (from DB)
    st.markdown("#### 🏆 Model Performance Leaderboard")
    try:
        if exp_stats.get("model_stats"):
            leaderboard = pd.DataFrame(exp_stats["model_stats"])
            st.dataframe(leaderboard, use_container_width=True, hide_index=True)
        else:
            st.info("No experiments recorded yet.")
    except Exception:
        st.info("Train models to see the leaderboard.")
    
    # Experiment History
    st.markdown("#### 📋 Experiment History")
    try:
        all_exp = get_all_experiments()
        if not all_exp.empty:
            display_cols = ["id", "experiment_name", "model_name", "problem_type", 
                           "best_score", "is_tuned", "feature_count", "created_at"]
            available_cols = [c for c in display_cols if c in all_exp.columns]
            st.dataframe(all_exp[available_cols], use_container_width=True, hide_index=True)
        else:
            st.info("No experiments yet.")
    except Exception:
        st.info("Database is empty.")
    
    # Prediction Log
    with st.expander("📊 Prediction Log"):
        try:
            all_preds = get_all_predictions()
            if not all_preds.empty:
                st.dataframe(all_preds, use_container_width=True, hide_index=True)
            else:
                st.info("No predictions logged yet.")
        except Exception:
            st.info("No predictions recorded.")
    
    # Custom SQL Query Interface
    st.markdown("---")
    st.markdown("#### 🔍 Custom SQL Query")
    st.markdown("""
    <div class="glass-card" style="padding: 12px;">
        <div style="color: #9CA3AF; font-size: 0.85rem;">
            Write custom <code>SELECT</code> queries against the database. 
            Available tables: <code>experiments</code>, <code>predictions</code>, 
            <code>datasets</code>, <code>pipeline_configs</code>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Preset queries
    preset_queries = {
        "-- Select a preset query --": "",
        "All experiments sorted by score": 
            "SELECT model_name, best_score, problem_type, is_tuned, created_at\nFROM experiments\nORDER BY best_score DESC",
        "Average score by model":
            "SELECT model_name, COUNT(*) as runs, ROUND(AVG(best_score), 4) as avg_score\nFROM experiments\nGROUP BY model_name\nORDER BY avg_score DESC",
        "Recent predictions with details":
            "SELECT p.model_name, p.prediction_value, p.confidence, p.created_at\nFROM predictions p\nORDER BY p.created_at DESC\nLIMIT 20",
        "Tuned vs untuned comparison":
            "SELECT model_name, is_tuned, ROUND(AVG(best_score), 4) as avg_score, COUNT(*) as runs\nFROM experiments\nGROUP BY model_name, is_tuned\nORDER BY model_name, is_tuned",
        "Experiments with most features":
            "SELECT model_name, feature_count, best_score, train_size\nFROM experiments\nORDER BY feature_count DESC\nLIMIT 10",
    }
    
    selected_preset = st.selectbox("Preset Queries", options=list(preset_queries.keys()))
    
    default_query = preset_queries.get(selected_preset, "")
    
    custom_query = st.text_area(
        "SQL Query",
        value=default_query,
        height=120,
        placeholder="SELECT * FROM experiments LIMIT 10",
    )
    
    if st.button("▶️ Run Query", use_container_width=True):
        if custom_query.strip():
            try:
                result_df = run_custom_query(custom_query)
                st.success(f"✅ Query returned {len(result_df)} rows")
                st.dataframe(result_df, use_container_width=True, hide_index=True)
            except ValueError as e:
                st.error(f"❌ {str(e)}")
        else:
            st.warning("Please enter a SQL query.")


# ============================================
# Tab 2: Statistical Profiling
# ============================================

with profiling_tab:
    st.markdown("### 📊 Advanced Statistical Profiling")
    
    if st.session_state.df is None:
        st.warning("⚠️ Upload a dataset first on the **📊 Data Upload** page.")
    else:
        df = st.session_state.df_original if st.session_state.df_original is not None else st.session_state.df
        target = st.session_state.target_column
        
        if st.button("🔬 Run Statistical Analysis", use_container_width=True, type="primary"):
            with st.spinner("🔄 Running statistical tests..."):
                report = generate_profiling_report(df, target)
                st.session_state["profiling_report"] = report
        
        if "profiling_report" in st.session_state and st.session_state["profiling_report"]:
            report = st.session_state["profiling_report"]
            
            # Quality Score
            st.markdown("#### 📈 Data Quality Score")
            q1, q2 = st.columns(2)
            
            with q1:
                for title, fig in report["figures"]:
                    if "Score" in title:
                        st.plotly_chart(fig, use_container_width=True)
            
            with q2:
                for title, fig in report["figures"]:
                    if "Breakdown" in title:
                        st.plotly_chart(fig, use_container_width=True)
            
            # Quality Details
            quality = report["quality_score"]
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Completeness</div>
                    <div class="metric-value">{quality['completeness']}/25</div>
                </div>
                """, unsafe_allow_html=True)
            with d2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Uniqueness</div>
                    <div class="metric-value">{quality['uniqueness']}/25</div>
                </div>
                """, unsafe_allow_html=True)
            with d3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Consistency</div>
                    <div class="metric-value">{quality['consistency']}/25</div>
                </div>
                """, unsafe_allow_html=True)
            with d4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Validity</div>
                    <div class="metric-value">{quality['validity']}/25</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Normality Tests
            st.markdown("#### 🔔 Normality Tests")
            st.markdown("""
            <div style="color: #9CA3AF; font-size: 0.85rem; margin-bottom: 12px;">
                Tests whether each feature follows a normal distribution.
                <b>Shapiro-Wilk</b> (best for n &lt; 5000) and <b>D'Agostino</b> (needs n ≥ 20).
                p-value &lt; 0.05 → data is NOT normally distributed.
            </div>
            """, unsafe_allow_html=True)
            
            normality_df = report["normality_tests"]
            if not normality_df.empty:
                st.dataframe(normality_df, use_container_width=True, hide_index=True)
            else:
                st.info("No numeric columns available for normality testing.")
            
            # Correlation Significance
            if "correlation_significance" in report and not report["correlation_significance"].empty:
                st.markdown("---")
                st.markdown("#### 📐 Correlation Significance Tests")
                st.markdown("""
                <div style="color: #9CA3AF; font-size: 0.85rem; margin-bottom: 12px;">
                    <b>Pearson r</b>: linear correlation | <b>Spearman ρ</b>: monotonic correlation.
                    p-value &lt; 0.05 → statistically significant relationship with target.
                </div>
                """, unsafe_allow_html=True)
                st.dataframe(report["correlation_significance"], use_container_width=True, hide_index=True)
            
            # Chi-Squared Test (for categorical features)
            cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
            if len(cat_cols) >= 2:
                st.markdown("---")
                st.markdown("#### χ² Chi-Squared Independence Test")
                c1, c2 = st.columns(2)
                with c1:
                    chi_col1 = st.selectbox("Variable 1", cat_cols, key="chi1")
                with c2:
                    chi_col2 = st.selectbox("Variable 2", [c for c in cat_cols if c != chi_col1], key="chi2")
                
                if st.button("Run Chi-Squared Test"):
                    result = chi_squared_test(df, chi_col1, chi_col2)
                    st.markdown(f"""
                    <div class="glass-card">
                        <div style="font-weight: 600;">Results: {chi_col1} vs {chi_col2}</div>
                        <div style="color: #9CA3AF; margin-top: 8px;">
                            χ² Statistic: <b>{result['chi2_statistic']}</b> | 
                            p-value: <b>{result['p_value']}</b> | 
                            Cramér's V: <b>{result['cramers_v']}</b><br>
                            <span style="color: {'#00D4AA' if result['significant'] else '#FFB74D'};">
                                {result['interpretation']}
                            </span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)


# ============================================
# Tab 3: Business Summary
# ============================================

with summary_tab:
    st.markdown("### 📝 Auto-Generated Business Summary")
    st.markdown("""
    <div class="glass-card" style="padding: 16px;">
        <div style="color: #9CA3AF;">
            Automatically generates a non-technical report summarizing your ML analysis — 
            perfect for stakeholder presentations and business reviews.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    if not st.session_state.training_done:
        st.warning("⚠️ Complete model training first to generate a business summary.")
    else:
        if st.button("📝 Generate Business Summary", use_container_width=True, type="primary"):
            with st.spinner("🔄 Generating summary..."):
                # Get quality score if available
                quality = None
                if "profiling_report" in st.session_state and st.session_state["profiling_report"]:
                    quality = st.session_state["profiling_report"]["quality_score"]
                
                summary = generate_business_summary(
                    dataset_info=st.session_state.dataset_info or {"shape": (0, 0), "total_missing": 0},
                    problem_type=st.session_state.problem_type,
                    target_column=st.session_state.target_column,
                    comparison_df=st.session_state.comparison_df,
                    best_model_name=st.session_state.best_model_name,
                    best_metrics=st.session_state.best_metrics,
                    selected_features=st.session_state.selected_features or [],
                    preprocessing_metadata=st.session_state.get("preprocessing_metadata"),
                    quality_score=quality,
                )
                st.session_state["business_summary"] = summary
        
        if "business_summary" in st.session_state and st.session_state["business_summary"]:
            summary = st.session_state["business_summary"]
            
            # Render each section
            for section_key in ["executive_summary", "data_quality", "model_performance", 
                              "key_insights", "recommendations", "limitations"]:
                if section_key in summary:
                    st.markdown(summary[section_key])
                    st.markdown("---")
            
            # Download as text
            full_text = format_summary_for_display(summary)
            st.download_button(
                label="📥 Download Business Report",
                data=full_text,
                file_name="automl_business_report.md",
                mime="text/markdown",
                use_container_width=True,
            )


# ============================================
# Tab 4: Pipeline Manager
# ============================================

with pipeline_tab:
    st.markdown("### 🔧 Pipeline Configuration Manager")
    st.markdown("""
    <div class="glass-card" style="padding: 16px;">
        <div style="color: #9CA3AF;">
            Save and reload complete pipeline configurations for <b>reproducibility</b>. 
            Each config stores preprocessing, feature engineering, and model settings.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    save_col, load_col = st.columns(2)
    
    with save_col:
        st.markdown("#### 💾 Save Current Pipeline")
        
        if st.session_state.training_done:
            config_name = st.text_input(
                "Configuration Name",
                value=f"Pipeline_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}",
                help="Give your pipeline a descriptive name",
            )
            config_notes = st.text_area("Notes (optional)", height=80, placeholder="e.g., 'Best config for iris classification'")
            
            if st.button("💾 Save Pipeline Config", use_container_width=True):
                preprocessing_config = {
                    "metadata": str(st.session_state.get("preprocessing_metadata", {})),
                }
                feature_config = {
                    "selected_features": st.session_state.selected_features or [],
                    "feature_count": len(st.session_state.selected_features or []),
                }
                model_config = {
                    "best_model": st.session_state.best_model_name,
                    "problem_type": st.session_state.problem_type,
                    "metrics": str(st.session_state.best_metrics or {}),
                }
                
                config_id = save_pipeline_config(
                    config_name=config_name,
                    preprocessing_config=preprocessing_config,
                    feature_config=feature_config,
                    model_config=model_config,
                    notes=config_notes,
                )
                st.success(f"✅ Pipeline config saved! (ID: {config_id})")
        else:
            st.info("Complete the full pipeline first to save a configuration.")
    
    with load_col:
        st.markdown("#### 📂 Saved Configurations")
        
        try:
            configs = get_all_pipeline_configs()
            if not configs.empty:
                st.dataframe(configs, use_container_width=True, hide_index=True)
                
                config_id = st.number_input("Load Config ID", min_value=1, value=1, step=1)
                if st.button("📂 Load Config Details"):
                    config = get_pipeline_config(int(config_id))
                    if config:
                        st.json(config)
                    else:
                        st.warning(f"Config ID {config_id} not found.")
            else:
                st.info("No saved configurations yet.")
        except Exception:
            st.info("No configurations saved yet.")
