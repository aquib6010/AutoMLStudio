"""
Page 3: Model Training — Train, evaluate, compare, and tune ML models.

Trains multiple models, displays comparison table and charts,
and performs hyperparameter tuning on the best models.
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model_trainer import train_all_models
from src.evaluation import compare_models, get_best_model, get_predictions
from src.hyperparameter_tuning import tune_best_models, get_param_grid
from src.visualization import plot_model_comparison
from src.utils import log_experiment
from src.database import save_experiment

# ============================================
# Page Config
# ============================================

st.set_page_config(page_title="AutoML Studio — Model Training", page_icon="🤖", layout="wide")

from src.theme import inject_theme
inject_theme()

# Init session state
for key in ["df", "df_cleaned", "target_column", "problem_type",
            "preprocessing_done", "feature_engineering_done",
            "X_train", "X_test", "y_train", "y_test", "selected_features",
            "trained_models", "comparison_df", "best_model_name", "best_model",
            "best_metrics", "training_done", "tuning_done", "tuning_results", "tuned_model",
            "shap_values", "shap_computed"]:
    if key not in st.session_state:
        st.session_state[key] = None if key not in ["preprocessing_done", "training_done",
                                                      "feature_engineering_done", "shap_computed",
                                                      "tuning_done"] else False


# ============================================
# Prerequisites Check
# ============================================

st.markdown('<div class="section-header">🤖 Model Training & Evaluation</div>', unsafe_allow_html=True)

if not st.session_state.feature_engineering_done:
    st.warning("⚠️ Please complete **📊 Data Upload** and **🧹 Preprocessing** steps first.")
    st.stop()

X_train = st.session_state.X_train
X_test = st.session_state.X_test
y_train = st.session_state.y_train
y_test = st.session_state.y_test
problem_type = st.session_state.problem_type

st.markdown(f"""
<div class="glass-card" style="padding: 18px;">
    <span style="color: #6B7280;">Ready to train:</span>
    <b style="color: #C4B5FD;">{len(X_train):,}</b> train samples | <b style="color: #C4B5FD;">{len(X_test):,}</b> test samples |
    <b style="color: #C4B5FD;">{len(X_train.columns)}</b> features |
    Type: <b style="color: #C4B5FD;">{problem_type.title()}</b>
</div>
""", unsafe_allow_html=True)


# ============================================
# Training Section
# ============================================

st.markdown("---")

train_tab, tune_tab, log_tab = st.tabs(["🏋️ Train Models", "🔧 Hyperparameter Tuning", "📝 Experiment Log"])

with train_tab:
    st.markdown("### Train All Models")
    
    models_list = (
        ["🔹 Logistic Regression", "🔹 Decision Tree", "🔹 Random Forest", "🔹 XGBoost"]
        if problem_type == "classification" else
        ["🔹 Linear Regression", "🔹 Decision Tree Regressor", "🔹 Random Forest Regressor", "🔹 Gradient Boosting"]
    )
    
    st.markdown(f"""
    <div class="glass-card" style="padding: 18px;">
        <div style="font-weight: 700; margin-bottom: 10px; color: #E5E7EB;">📋 Models to Train:</div>
        <div style="color: #9CA3AF; display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
            {''.join(f'<div>{m}</div>' for m in models_list)}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("🚀 Train All Models", use_container_width=True, type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        model_status = st.empty()
        
        def progress_callback(model_name, idx, total):
            progress_bar.progress(idx / total)
            status_text.text(f"Training: {model_name} ({idx}/{total})")
        
        with st.spinner("🔄 Training models..."):
            # Train all models
            trained_models = train_all_models(
                X_train, y_train, problem_type,
                progress_callback=progress_callback,
            )
            
            # Evaluate all models
            status_text.text("📊 Evaluating models...")
            comparison_df = compare_models(trained_models, X_test, y_test, problem_type)
            
            # Get best model
            best_name, best_model, best_metrics = get_best_model(
                trained_models, comparison_df, problem_type,
            )
            
            # Save to session state
            st.session_state.trained_models = trained_models
            st.session_state.comparison_df = comparison_df
            st.session_state.best_model_name = best_name
            st.session_state.best_model = best_model
            st.session_state.best_metrics = best_metrics
            st.session_state.training_done = True
            st.session_state.shap_computed = False
            st.session_state.tuning_done = False
            
            # Log experiment (JSON + SQLite)
            for _, row in comparison_df.iterrows():
                log_experiment(
                    experiment_name="initial_training",
                    params={"features": len(X_train.columns), "train_size": len(X_train)},
                    metrics=row.to_dict(),
                    model_name=row["Model"],
                )
                # Save to SQLite database
                primary_score = row.get("F1-Score", row.get("R² Score", 0))
                save_experiment(
                    experiment_name="initial_training",
                    model_name=row["Model"],
                    problem_type=problem_type,
                    parameters={"features": len(X_train.columns)},
                    metrics=row.to_dict(),
                    feature_count=len(X_train.columns),
                    train_size=len(X_train),
                    test_size=len(X_test),
                    best_score=float(primary_score),
                )
            
        progress_bar.progress(100)
        status_text.text("✅ All models trained and evaluated!")
        st.success(f"🏆 **Best Model: {best_name}**")
    
    # Display Results
    if st.session_state.training_done and st.session_state.comparison_df is not None:
        st.markdown("---")
        st.markdown("### 📊 Model Comparison")
        
        comparison_df = st.session_state.comparison_df
        
        # Highlight best model
        st.markdown(f"""
        <div class="glass-card" style="border-left: 4px solid #00D4AA;">
            <div style="display: flex; align-items: center; gap: 14px;">
                <div style="
                    font-size: 2.5rem;
                    animation: bounce 2s ease-in-out infinite;
                    filter: drop-shadow(0 0 16px rgba(0,212,170,0.4));
                ">🏆</div>
                <div>
                    <div style="font-weight: 800; font-size: 1.3rem; color: #00D4AA; text-shadow: 0 0 16px rgba(0,212,170,0.3);">
                        {st.session_state.best_model_name}
                    </div>
                    <div style="color: #6B7280;">Best performing model</div>
                </div>
            </div>
        </div>
        <style>
        @keyframes bounce {{
            0%, 20%, 50%, 80%, 100% {{ transform: translateY(0); }}
            40% {{ transform: translateY(-8px); }}
            60% {{ transform: translateY(-4px); }}
        }}
        </style>
        """, unsafe_allow_html=True)
        
        # Metrics cards for best model
        best = st.session_state.best_metrics
        metric_cols = [k for k in best.keys() if k != "Model"]
        cols = st.columns(len(metric_cols))
        
        for col, metric_name in zip(cols, metric_cols):
            with col:
                val = best[metric_name]
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{metric_name}</div>
                    <div class="metric-value">{val:.4f}</div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Comparison table
        st.markdown("**All Models:**")
        styled_df = comparison_df.copy()
        st.dataframe(
            styled_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn("Model", width="medium"),
            },
        )
        
        # Comparison chart
        fig = plot_model_comparison(comparison_df, problem_type, "📊 Model Performance Comparison")
        st.plotly_chart(fig, use_container_width=True)


with tune_tab:
    st.markdown("### 🔧 Hyperparameter Tuning")
    
    if not st.session_state.training_done:
        st.info("⚡ Train models first on the Training tab.")
        st.stop()
    
    st.markdown("""
    <div class="glass-card" style="padding: 18px;">
        <div style="color: #9CA3AF;">
            Hyperparameter tuning uses <b style="color: #C4B5FD;">RandomizedSearchCV</b> to find the optimal 
            configuration for your best models. This can significantly improve performance.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        n_top = st.selectbox("Models to tune", [1, 2, 3], index=1,
                              help="Number of top models to tune")
    with col2:
        tune_method = st.selectbox("Search method", ["random", "grid"],
                                    help="Random is faster, Grid is exhaustive")
    
    # Show which models will be tuned
    top_models = st.session_state.comparison_df.head(n_top)["Model"].tolist()
    st.markdown(f"**Models selected for tuning:** {', '.join(top_models)}")
    
    for model_name in top_models:
        param_grid = get_param_grid(model_name)
        if param_grid:
            with st.expander(f"🔍 {model_name} — Search Space"):
                for param, values in param_grid.items():
                    st.text(f"  {param}: {values}")
    
    if st.button("🔧 Start Hyperparameter Tuning", use_container_width=True, type="primary"):
        with st.spinner(f"🔄 Tuning {n_top} model(s)... This may take a few minutes."):
            tuning_results = tune_best_models(
                trained_models=st.session_state.trained_models,
                comparison_df=st.session_state.comparison_df,
                X_train=X_train,
                y_train=y_train,
                problem_type=problem_type,
                top_n=n_top,
                method=tune_method,
            )
            
            st.session_state.tuning_results = tuning_results
            st.session_state.tuning_done = True
            
            # Update best model with tuned version
            best_tuned_name = None
            best_tuned_score = -np.inf
            for name, result in tuning_results.items():
                if result["score"] > best_tuned_score:
                    best_tuned_score = result["score"]
                    best_tuned_name = name
            
            if best_tuned_name and best_tuned_score > 0:
                st.session_state.tuned_model = tuning_results[best_tuned_name]["model"]
                st.session_state.best_model = tuning_results[best_tuned_name]["model"]
                st.session_state.best_model_name = f"{best_tuned_name} (Tuned)"
                st.session_state.shap_computed = False
                
                # Re-evaluate tuned model
                from src.evaluation import evaluate_classification, evaluate_regression
                if problem_type == "classification":
                    metrics = evaluate_classification(
                        st.session_state.best_model, X_test, y_test,
                        st.session_state.best_model_name,
                    )
                else:
                    metrics = evaluate_regression(
                        st.session_state.best_model, X_test, y_test,
                        st.session_state.best_model_name,
                    )
                st.session_state.best_metrics = metrics
                
                # Log tuned experiment (JSON + SQLite)
                log_experiment(
                    experiment_name="hyperparameter_tuning",
                    params=tuning_results[best_tuned_name]["params"],
                    metrics=metrics,
                    model_name=st.session_state.best_model_name,
                )
                primary_score = metrics.get("F1-Score", metrics.get("R² Score", 0))
                save_experiment(
                    experiment_name="hyperparameter_tuning",
                    model_name=st.session_state.best_model_name,
                    problem_type=problem_type,
                    parameters=tuning_results[best_tuned_name]["params"],
                    metrics=metrics,
                    feature_count=len(X_train.columns),
                    train_size=len(X_train),
                    test_size=len(X_test),
                    best_score=float(primary_score),
                    is_tuned=True,
                )
        
        st.success("✅ Hyperparameter tuning complete!")
        
        # Display results
        for name, result in tuning_results.items():
            st.markdown(f"""
            <div class="glass-card">
                <div style="font-weight: 700; font-size: 1.1rem; color: #E5E7EB;">🔧 {name}</div>
                <div style="color: #9CA3AF; margin: 10px 0;">
                    Best CV Score: <b style="color: #00D4AA; text-shadow: 0 0 8px rgba(0,212,170,0.3);">{result['score']:.4f}</b>
                </div>
                <div style="color: #6B7280; font-size: 0.85rem;">
                    Best Parameters: {result['params']}
                </div>
            </div>
            """, unsafe_allow_html=True)


with log_tab:
    st.markdown("### 📝 Experiment Log")
    
    from src.utils import load_experiments
    experiments = load_experiments()
    
    if experiments:
        exp_df = pd.DataFrame(experiments)
        st.dataframe(exp_df, use_container_width=True, hide_index=True)
    else:
        st.info("No experiments logged yet. Train some models first!")


# Navigation
if st.session_state.training_done:
    st.markdown("---")
    st.info("✅ **Models trained!** Navigate to **📈 Results** for visualizations and SHAP analysis.")
