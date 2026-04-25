"""
visualization.py — Interactive Plotly charts for the AutoML dashboard.

Provides correlation heatmaps, feature importance plots,
prediction vs actual graphs, confusion matrices, ROC curves,
and learning curves — all as interactive Plotly figures.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
from src.utils import logger


# ============================================
# Color Palette
# ============================================

COLORS = {
    "primary": "#667EEA",
    "secondary": "#764BA2",
    "success": "#00D4AA",
    "warning": "#FFB74D",
    "danger": "#EF5350",
    "info": "#42A5F5",
    "gradient": ["#667EEA", "#764BA2", "#00D4AA", "#FFB74D", "#42A5F5", "#EF5350"],
    "sequential": px.colors.sequential.Viridis,
}

LAYOUT_DEFAULTS = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#E0E0E0"),
    margin=dict(l=40, r=40, t=50, b=40),
)


def _apply_layout(fig, title: str = "", height: int = 500):
    """Apply consistent dark theme layout to a figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#FFFFFF")),
        height=height,
        **LAYOUT_DEFAULTS,
    )
    return fig


# ============================================
# Correlation Heatmap
# ============================================

def plot_correlation_heatmap(df: pd.DataFrame, title: str = "Feature Correlation Heatmap") -> go.Figure:
    """
    Create an interactive correlation heatmap for numeric features.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    
    if numeric_df.empty:
        logger.warning("No numeric columns for correlation heatmap")
        return go.Figure()
    
    corr = numeric_df.corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale="RdBu_r",
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=10),
        hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
        colorbar=dict(title="Correlation"),
    ))
    
    _apply_layout(fig, title, height=max(400, len(corr.columns) * 35))
    
    return fig


# ============================================
# Feature Importance
# ============================================

def plot_feature_importance(
    model,
    feature_names: list,
    title: str = "Feature Importance",
    top_n: int = 20,
) -> go.Figure:
    """
    Create a horizontal bar chart of feature importances.
    Works with any model that has feature_importances_ or coef_ attribute.
    """
    # Extract importance values
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).flatten()
        if len(importances) != len(feature_names):
            importances = np.abs(model.coef_[0]) if model.coef_.ndim > 1 else importances
    else:
        logger.warning("Model does not support feature importance extraction")
        return go.Figure()
    
    # Ensure lengths match
    if len(importances) != len(feature_names):
        feature_names = [f"Feature {i}" for i in range(len(importances))]
    
    # Sort and limit to top_n
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
    }).sort_values("Importance", ascending=True).tail(top_n)
    
    fig = go.Figure(go.Bar(
        x=importance_df["Importance"],
        y=importance_df["Feature"],
        orientation="h",
        marker=dict(
            color=importance_df["Importance"],
            colorscale=[[0, COLORS["info"]], [1, COLORS["primary"]]],
        ),
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
    ))
    
    _apply_layout(fig, title, height=max(400, len(importance_df) * 30))
    fig.update_xaxes(title="Importance Score", gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.1)")
    
    return fig


# ============================================
# Prediction vs Actual (Regression)
# ============================================

def plot_prediction_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Prediction vs Actual",
) -> go.Figure:
    """
    Create a scatter plot comparing predicted vs actual values (regression).
    """
    fig = go.Figure()
    
    # Scatter of predictions
    fig.add_trace(go.Scatter(
        x=y_true,
        y=y_pred,
        mode="markers",
        name="Predictions",
        marker=dict(
            color=COLORS["primary"],
            size=8,
            opacity=0.6,
            line=dict(width=1, color=COLORS["secondary"]),
        ),
        hovertemplate="Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
    ))
    
    # Perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        name="Perfect Prediction",
        line=dict(color=COLORS["success"], dash="dash", width=2),
    ))
    
    _apply_layout(fig, title)
    fig.update_xaxes(title="Actual Values", gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(title="Predicted Values", gridcolor="rgba(255,255,255,0.1)")
    
    return fig


# ============================================
# Confusion Matrix (Classification)
# ============================================

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list = None,
    title: str = "Confusion Matrix",
) -> go.Figure:
    """
    Create an interactive confusion matrix heatmap.
    """
    from sklearn.metrics import confusion_matrix as cm_func
    
    cm = cm_func(y_true, y_pred)
    
    if labels is None:
        labels = [str(i) for i in sorted(np.unique(y_true))]
    
    # Normalize for color intensity, show raw counts in text
    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    
    text_annotations = [[f"{cm[i][j]}<br>({cm_normalized[i][j]:.1%})"
                        for j in range(len(labels))] for i in range(len(labels))]
    
    fig = go.Figure(data=go.Heatmap(
        z=cm_normalized,
        x=[f"Pred: {l}" for l in labels],
        y=[f"True: {l}" for l in labels],
        colorscale=[[0, "#1A1F2E"], [1, COLORS["primary"]]],
        text=text_annotations,
        texttemplate="%{text}",
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{text}<extra></extra>",
        showscale=False,
    ))
    
    _apply_layout(fig, title, height=max(400, len(labels) * 60))
    fig.update_xaxes(title="Predicted Label")
    fig.update_yaxes(title="True Label")
    
    return fig


# ============================================
# Residuals Plot (Regression)
# ============================================

def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Residual Distribution",
) -> go.Figure:
    """
    Plot the distribution of residuals (y_true - y_pred).
    """
    residuals = np.array(y_true) - np.array(y_pred)
    
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=residuals,
        nbinsx=40,
        name="Residuals",
        marker=dict(
            color=COLORS["primary"],
            line=dict(color=COLORS["secondary"], width=1),
        ),
        opacity=0.8,
        hovertemplate="Residual: %{x:.2f}<br>Count: %{y}<extra></extra>",
    ))
    
    # Add zero line
    fig.add_vline(x=0, line=dict(color=COLORS["success"], dash="dash", width=2))
    
    _apply_layout(fig, title)
    fig.update_xaxes(title="Residual (Actual - Predicted)", gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(title="Count", gridcolor="rgba(255,255,255,0.1)")
    
    return fig


# ============================================
# ROC Curve (Classification)
# ============================================

def plot_roc_curve(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    title: str = "ROC Curve",
) -> go.Figure:
    """
    Plot the ROC curve for a classification model.
    Supports binary and multiclass (one-vs-rest).
    """
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize
    
    fig = go.Figure()
    classes = sorted(np.unique(y_test))
    n_classes = len(classes)
    
    try:
        if n_classes == 2:
            # Binary classification
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                y_prob = model.decision_function(X_test)
            else:
                return go.Figure()
            
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode="lines",
                name=f"ROC (AUC = {roc_auc:.3f})",
                line=dict(color=COLORS["primary"], width=2),
                fill="tozeroy",
                fillcolor="rgba(102,126,234,0.1)",
            ))
        
        else:
            # Multiclass — one-vs-rest
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)
            else:
                return go.Figure()
            
            y_bin = label_binarize(y_test, classes=classes)
            
            for i, cls in enumerate(classes):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                fig.add_trace(go.Scatter(
                    x=fpr, y=tpr,
                    mode="lines",
                    name=f"Class {cls} (AUC = {roc_auc:.3f})",
                    line=dict(color=COLORS["gradient"][i % len(COLORS["gradient"])], width=2),
                ))
    
    except Exception as e:
        logger.warning(f"ROC curve generation failed: {str(e)}")
        return go.Figure()
    
    # Diagonal line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(color="gray", dash="dash", width=1),
    ))
    
    _apply_layout(fig, title)
    fig.update_xaxes(title="False Positive Rate", gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(title="True Positive Rate", gridcolor="rgba(255,255,255,0.1)")
    
    return fig


# ============================================
# Model Comparison Bar Chart
# ============================================

def plot_model_comparison(
    comparison_df: pd.DataFrame,
    problem_type: str,
    title: str = "Model Comparison",
) -> go.Figure:
    """
    Create a grouped bar chart comparing all models across metrics.
    """
    if comparison_df.empty:
        return go.Figure()
    
    metric_cols = [c for c in comparison_df.columns if c != "Model"]
    
    fig = go.Figure()
    
    for i, metric in enumerate(metric_cols):
        fig.add_trace(go.Bar(
            x=comparison_df["Model"],
            y=comparison_df[metric],
            name=metric,
            marker_color=COLORS["gradient"][i % len(COLORS["gradient"])],
            hovertemplate=f"<b>%{{x}}</b><br>{metric}: %{{y:.4f}}<extra></extra>",
        ))
    
    _apply_layout(fig, title)
    fig.update_layout(
        barmode="group",
        xaxis_title="Model",
        yaxis_title="Score",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1,
        ),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")
    
    return fig


# ============================================
# Distribution Plot
# ============================================

def plot_distribution(
    series: pd.Series,
    title: str = "Distribution",
    color: str = None,
) -> go.Figure:
    """
    Create a histogram with KDE overlay for a numeric series.
    """
    color = color or COLORS["primary"]
    
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=series.dropna(),
        nbinsx=40,
        name="Distribution",
        marker=dict(color=color, line=dict(color=COLORS["secondary"], width=1)),
        opacity=0.8,
        histnorm="probability density",
    ))
    
    _apply_layout(fig, title)
    fig.update_xaxes(title=series.name if hasattr(series, "name") else "", gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(title="Density", gridcolor="rgba(255,255,255,0.1)")
    
    return fig


# ============================================
# Box Plot for Outlier Visualization
# ============================================

def plot_box_plots(
    df: pd.DataFrame,
    columns: list = None,
    title: str = "Feature Box Plots",
) -> go.Figure:
    """
    Create box plots for outlier visualization.
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not columns:
        return go.Figure()
    
    # Limit to 15 columns for readability
    columns = columns[:15]
    
    fig = go.Figure()
    
    for i, col in enumerate(columns):
        fig.add_trace(go.Box(
            y=df[col].dropna(),
            name=col,
            marker_color=COLORS["gradient"][i % len(COLORS["gradient"])],
            boxmean=True,
        ))
    
    _apply_layout(fig, title, height=500)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")
    
    return fig
