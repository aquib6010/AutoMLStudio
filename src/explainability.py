"""
explainability.py — SHAP-based model explainability.

Integrates SHAP (SHapley Additive exPlanations) to provide
transparent, interpretable explanations for model predictions.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import shap
from src.utils import logger


# ============================================
# SHAP Value Computation
# ============================================

def compute_shap_values(
    model,
    X: pd.DataFrame,
    max_samples: int = 200,
) -> tuple:
    """
    Compute SHAP values for model predictions.
    
    Uses TreeExplainer for tree-based models, KernelExplainer as fallback.
    Limits samples for performance.
    
    Args:
        model: Trained model.
        X: Feature matrix.
        max_samples: Maximum samples for explanation (performance).
        
    Returns:
        Tuple of (shap.Explanation, explainer).
    """
    X_sample = X.head(max_samples) if len(X) > max_samples else X.copy()
    
    try:
        # Try TreeExplainer first (fast, for tree-based models)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_sample)
        logger.info(f"SHAP computed with TreeExplainer for {len(X_sample)} samples")
        return shap_values, explainer
        
    except Exception:
        try:
            # Fallback to KernelExplainer (slower, works for any model)
            background = shap.sample(X_sample, min(50, len(X_sample)))
            explainer = shap.KernelExplainer(model.predict, background)
            shap_values_raw = explainer.shap_values(X_sample.head(min(50, len(X_sample))))
            
            # Wrap in Explanation object
            shap_values = shap.Explanation(
                values=shap_values_raw,
                base_values=explainer.expected_value,
                data=X_sample.head(min(50, len(X_sample))).values,
                feature_names=X_sample.columns.tolist(),
            )
            
            logger.info(f"SHAP computed with KernelExplainer for {min(50, len(X_sample))} samples")
            return shap_values, explainer
            
        except Exception as e:
            logger.error(f"SHAP computation failed: {str(e)}")
            raise RuntimeError(f"Could not compute SHAP values: {str(e)}")


# ============================================
# SHAP Summary Plot (Plotly)
# ============================================

def plot_shap_summary(
    shap_values,
    X: pd.DataFrame,
    title: str = "SHAP Feature Importance (Global)",
    top_n: int = 15,
) -> go.Figure:
    """
    Create an interactive bar chart of mean |SHAP| values per feature.
    Replaces the static shap.summary_plot with Plotly.
    """
    # Extract SHAP values array
    if hasattr(shap_values, "values"):
        vals = shap_values.values
    else:
        vals = np.array(shap_values)
    
    # Handle multi-output (classification with > 2 classes)
    if vals.ndim == 3:
        vals = np.abs(vals).mean(axis=2)
    
    feature_names = X.columns.tolist() if hasattr(X, "columns") else [f"Feature {i}" for i in range(vals.shape[1])]
    
    # Mean absolute SHAP value per feature
    mean_shap = np.abs(vals).mean(axis=0)
    
    if len(mean_shap) != len(feature_names):
        feature_names = [f"Feature {i}" for i in range(len(mean_shap))]
    
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean |SHAP|": mean_shap,
    }).sort_values("Mean |SHAP|", ascending=True).tail(top_n)
    
    fig = go.Figure(go.Bar(
        x=importance_df["Mean |SHAP|"],
        y=importance_df["Feature"],
        orientation="h",
        marker=dict(
            color=importance_df["Mean |SHAP|"],
            colorscale=[[0, "#42A5F5"], [0.5, "#667EEA"], [1, "#764BA2"]],
        ),
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
    ))
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#FFFFFF")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=max(400, len(importance_df) * 30),
        margin=dict(l=40, r=40, t=50, b=40),
        font=dict(family="Inter, sans-serif", color="#E0E0E0"),
        xaxis_title="Mean |SHAP| Value",
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")
    
    return fig


# ============================================
# SHAP Waterfall Plot (Single Prediction)
# ============================================

def plot_shap_waterfall(
    shap_values,
    idx: int = 0,
    title: str = "SHAP Waterfall — Single Prediction",
    top_n: int = 12,
) -> go.Figure:
    """
    Create a waterfall chart showing feature contributions for a single prediction.
    """
    # Extract values for specific instance
    if hasattr(shap_values, "values"):
        vals = shap_values.values
        base = shap_values.base_values
        feature_names = (shap_values.feature_names 
                        if hasattr(shap_values, "feature_names") and shap_values.feature_names is not None
                        else [f"Feature {i}" for i in range(vals.shape[1])])
    else:
        return go.Figure()
    
    # Handle multi-class
    if vals.ndim == 3:
        vals = vals[:, :, 0]
    
    instance_vals = vals[idx]
    base_value = base[idx] if hasattr(base, '__len__') and not isinstance(base, (int, float)) else base
    if hasattr(base_value, '__len__'):
        base_value = base_value[0] if len(base_value) > 0 else 0
    
    # Sort by absolute value, take top N
    sorted_idx = np.argsort(np.abs(instance_vals))[::-1][:top_n]
    
    features = [feature_names[i] for i in sorted_idx]
    values = instance_vals[sorted_idx]
    
    # Build waterfall data
    colors = ["#00D4AA" if v >= 0 else "#EF5350" for v in values]
    
    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation="h",
        marker_color=colors,
        hovertemplate="<b>%{y}</b><br>SHAP Value: %{x:.4f}<extra></extra>",
    ))
    
    fig.add_vline(x=0, line=dict(color="white", width=1, dash="dash"))
    
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sup>Base value: {float(base_value):.3f} | "
                 f"Prediction: {float(base_value + sum(instance_vals)):.3f}</sup>",
            font=dict(size=16, color="#FFFFFF"),
        ),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=max(400, len(features) * 35),
        margin=dict(l=40, r=40, t=70, b=40),
        font=dict(family="Inter, sans-serif", color="#E0E0E0"),
        xaxis_title="SHAP Value (impact on prediction)",
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")
    
    return fig


# ============================================
# Feature Contribution Table
# ============================================

def get_feature_contributions(
    shap_values,
    feature_names: list,
    idx: int = 0,
) -> pd.DataFrame:
    """
    Get a sorted table of feature contributions for a specific prediction.
    
    Returns:
        DataFrame with Feature, SHAP Value, Absolute Value, Direction columns.
    """
    if hasattr(shap_values, "values"):
        vals = shap_values.values
    else:
        vals = np.array(shap_values)
    
    if vals.ndim == 3:
        vals = vals[:, :, 0]
    
    instance_vals = vals[idx]
    
    if len(feature_names) != len(instance_vals):
        feature_names = [f"Feature {i}" for i in range(len(instance_vals))]
    
    contrib_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": instance_vals,
        "Absolute Value": np.abs(instance_vals),
        "Direction": ["↑ Positive" if v >= 0 else "↓ Negative" for v in instance_vals],
    }).sort_values("Absolute Value", ascending=False).reset_index(drop=True)
    
    return contrib_df
