"""
Page 5: Prediction — Make predictions and export the trained model.

Provides a dynamic input form based on feature columns, generates
predictions with confidence/SHAP explanations, and allows model download.
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils import get_model_bytes, log_experiment
from src.explainability import compute_shap_values, plot_shap_waterfall
from src.database import save_prediction

# ============================================
# Page Config
# ============================================

st.set_page_config(page_title="AutoML Studio — Prediction", page_icon="🎯", layout="wide")

from src.theme import inject_theme
inject_theme()

# Init session state
for key in ["df", "df_original", "df_cleaned", "target_column", "problem_type",
            "preprocessing_done", "feature_engineering_done", "training_done",
            "X_train", "X_test", "y_train", "y_test", "selected_features",
            "trained_models", "comparison_df", "best_model_name", "best_model",
            "best_metrics", "shap_values", "shap_computed", "scaler",
            "prediction_history", "tuned_model"]:
    if key not in st.session_state:
        if key == "prediction_history":
            st.session_state[key] = []
        elif key in ["preprocessing_done", "training_done", "feature_engineering_done", "shap_computed"]:
            st.session_state[key] = False
        else:
            st.session_state[key] = None


# ============================================
# Prerequisites
# ============================================

st.markdown('<div class="section-header">🎯 Prediction Interface</div>', unsafe_allow_html=True)

if st.session_state.best_model is None:
    st.warning("⚠️ Please train models first on the **🤖 Model Training** page.")
    st.stop()


# ============================================
# Three Tabs: Predict, Export, History
# ============================================

predict_tab, export_tab, history_tab = st.tabs(["🎯 Make Prediction", "💾 Export Model", "📜 Prediction History"])


# ============================================
# Tab 1: Prediction Input Form
# ============================================

with predict_tab:
    st.markdown("### Enter Feature Values")
    st.markdown("""
    <div class="glass-card" style="padding: 16px;">
        <div style="color: #9CA3AF;">
            Fill in the feature values below and click <b>Predict</b> to get 
            the model's prediction. Values are pre-filled with test set medians.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    features = st.session_state.selected_features
    X_train = st.session_state.X_train
    best_model = st.session_state.best_model
    problem_type = st.session_state.problem_type
    
    # Create dynamic input form
    input_values = {}
    
    # Display inputs in columns for better layout
    n_cols = 3
    feature_groups = [features[i:i + n_cols] for i in range(0, len(features), n_cols)]
    
    for group in feature_groups:
        cols = st.columns(n_cols)
        for i, feature in enumerate(group):
            with cols[i]:
                # Get statistics for sensible defaults
                if feature in X_train.columns:
                    col_data = X_train[feature]
                    default_val = float(col_data.median())
                    min_val = float(col_data.min())
                    max_val = float(col_data.max())
                    
                    input_values[feature] = st.number_input(
                        feature,
                        value=default_val,
                        min_value=min_val - abs(min_val) * 0.5 if min_val != 0 else min_val - 1.0,
                        max_value=max_val + abs(max_val) * 0.5 if max_val != 0 else max_val + 1.0,
                        format="%.4f",
                        key=f"input_{feature}",
                    )
                else:
                    input_values[feature] = st.number_input(
                        feature, value=0.0, format="%.4f",
                        key=f"input_{feature}",
                    )
    
    st.markdown("---")
    
    # Predict Button
    if st.button("🎯 Generate Prediction", use_container_width=True, type="primary"):
        with st.spinner("🔄 Running prediction..."):
            # Create input DataFrame
            input_df = pd.DataFrame([input_values])
            
            # Ensure column order matches training data
            input_df = input_df[features]
            
            # Apply scaler if used during training
            if st.session_state.scaler is not None:
                try:
                    input_df[features] = st.session_state.scaler.transform(input_df[features])
                except Exception:
                    pass  # If scaling fails, use raw values
            
            # Make prediction
            prediction = best_model.predict(input_df)[0]
            
            # Get probability for classification
            confidence = None
            if problem_type == "classification" and hasattr(best_model, "predict_proba"):
                proba = best_model.predict_proba(input_df)[0]
                confidence = float(max(proba))
            
            # Display result
            st.markdown(f"""
            <div class="prediction-result">
                <div style="font-size: 1.1rem; color: #9CA3AF;">Prediction Result</div>
                <div class="prediction-value">{prediction}</div>
                <div style="color: #9CA3AF;">
                    Model: <b>{st.session_state.best_model_name}</b>
                    {f' | Confidence: <b>{confidence:.1%}</b>' if confidence else ''}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Confidence bar for classification
            if confidence is not None:
                st.markdown("**Prediction Confidence:**")
                st.progress(confidence)
                
                if hasattr(best_model, "predict_proba"):
                    proba = best_model.predict_proba(input_df)[0]
                    classes = best_model.classes_ if hasattr(best_model, "classes_") else range(len(proba))
                    
                    import plotly.graph_objects as go
                    fig = go.Figure(go.Bar(
                        x=[str(c) for c in classes],
                        y=proba,
                        marker_color=["#00D4AA" if p == max(proba) else "#667EEA" for p in proba],
                        hovertemplate="Class: %{x}<br>Probability: %{y:.4f}<extra></extra>",
                    ))
                    fig.update_layout(
                        title="Class Probabilities",
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=300,
                        xaxis_title="Class",
                        yaxis_title="Probability",
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Save to history (session + SQLite database)
            history_entry = {
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                "prediction": str(prediction),
                "confidence": f"{confidence:.4f}" if confidence else "N/A",
                "model": st.session_state.best_model_name,
                **{f: f"{v:.4f}" for f, v in input_values.items()},
            }
            st.session_state.prediction_history.append(history_entry)
            
            # Persist to SQLite database
            try:
                save_prediction(
                    model_name=st.session_state.best_model_name,
                    input_features=input_values,
                    prediction_value=str(prediction),
                    confidence=confidence,
                    problem_type=problem_type,
                )
            except Exception:
                pass  # Don't block prediction on DB errors
            
            # SHAP explanation for this prediction
            with st.expander("🧠 SHAP Explanation for This Prediction", expanded=True):
                try:
                    shap_vals, _ = compute_shap_values(best_model, input_df, max_samples=1)
                    fig_waterfall = plot_shap_waterfall(
                        shap_vals, idx=0,
                        title="Feature Contributions",
                    )
                    st.plotly_chart(fig_waterfall, use_container_width=True)
                except Exception as e:
                    st.info(f"SHAP explanation not available for this model type: {str(e)}")


# ============================================
# Tab 2: Model Export
# ============================================

with export_tab:
    st.markdown("### 💾 Download Trained Model")
    
    st.markdown(f"""
    <div class="glass-card">
        <div style="display: flex; align-items: center; gap: 16px;">
            <div style="font-size: 3rem;">🏆</div>
            <div>
                <div style="font-weight: 700; font-size: 1.3rem; color: #E0E0E0;">
                    {st.session_state.best_model_name}
                </div>
                <div style="color: #9CA3AF;">
                    Best performing model — ready for download
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Model details
    if st.session_state.best_metrics:
        st.markdown("**Model Performance:**")
        metrics = st.session_state.best_metrics
        metric_cols = [k for k in metrics.keys() if k != "Model"]
        cols = st.columns(len(metric_cols))
        for col, name in zip(cols, metric_cols):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{name}</div>
                    <div class="metric-value">{metrics[name]:.4f}</div>
                </div>
                """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Download button
    col1, col2 = st.columns(2)
    
    with col1:
        model_bytes = get_model_bytes(st.session_state.best_model)
        model_filename = f"automl_best_model_{st.session_state.best_model_name.replace(' ', '_').replace('(', '').replace(')', '')}.pkl"
        
        st.download_button(
            label="📥 Download Model (.pkl)",
            data=model_bytes,
            file_name=model_filename,
            mime="application/octet-stream",
            use_container_width=True,
            type="primary",
        )
        st.markdown(f"<div style='color: #9CA3AF; font-size: 0.8rem; text-align: center;'>File: {model_filename} ({len(model_bytes) / 1024:.1f} KB)</div>", unsafe_allow_html=True)
    
    with col2:
        # Also offer to download all models
        if st.session_state.trained_models:
            st.markdown("**All Trained Models:**")
            for name, model in st.session_state.trained_models.items():
                model_data = get_model_bytes(model)
                safe_name = name.replace(" ", "_").lower()
                st.download_button(
                    label=f"📥 {name}",
                    data=model_data,
                    file_name=f"automl_{safe_name}.pkl",
                    mime="application/octet-stream",
                    key=f"download_{safe_name}",
                    use_container_width=True,
                )
    
    # Usage instructions
    st.markdown("---")
    st.markdown("### 📖 How to Use the Downloaded Model")
    
    st.code("""
import joblib
import pandas as pd

# Load the model
model = joblib.load("automl_best_model.pkl")

# Prepare your data (same features as training)
new_data = pd.DataFrame({
    # Add your feature values here
    "feature_1": [value1],
    "feature_2": [value2],
    # ...
})

# Make predictions
predictions = model.predict(new_data)
print("Predictions:", predictions)

# For classification, get probabilities
if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(new_data)
    print("Probabilities:", probabilities)
""", language="python")
    
    # Feature list for reference
    with st.expander("📋 Required Features (for inference)"):
        if st.session_state.selected_features:
            feature_df = pd.DataFrame({
                "Feature": st.session_state.selected_features,
                "Index": range(len(st.session_state.selected_features)),
            })
            st.dataframe(feature_df, use_container_width=True, hide_index=True)


# ============================================
# Tab 3: Prediction History
# ============================================

with history_tab:
    st.markdown("### 📜 Prediction History")
    
    if st.session_state.prediction_history:
        history_df = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        
        # Download history
        csv = history_df.to_csv(index=False)
        st.download_button(
            label="📥 Download History (CSV)",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
        
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.prediction_history = []
            st.rerun()
    else:
        st.markdown("""
        <div class="glass-card" style="text-align: center; padding: 40px;">
            <div style="font-size: 3rem;">📜</div>
            <div style="color: #9CA3AF; margin-top: 12px;">
                No predictions made yet. Go to the Prediction tab to make your first prediction!
            </div>
        </div>
        """, unsafe_allow_html=True)
